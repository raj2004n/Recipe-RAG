import logging
from collections.abc import Sequence

from ..domain.recipe_format import recipe_to_string
from .generator_evaluator import structural_checks
from .scoring import (
    CONTEXT_ITEMS,
    REQUEST_ITEMS,
    RUBRIC_ITEM_IDS,
    budget_texts,
    items_pass,
    mean,
    rubric_judgment,
)


logger = logging.getLogger(__name__)

# The fields whose values make up a recipe's tag vector, in vector order.
TAG_FIELDS = (
    "course",
    "format",
    "main_ingredient",
    "methods",
    "served_temperature",
    "occasions",
    "dietary",
)


def tag_vector(record: dict) -> tuple:
    """A recipe's seven tag values in a fixed order, list fields sorted."""
    return tuple(
        tuple(sorted(record[field])) if isinstance(record[field], list) else record[field]
        for field in TAG_FIELDS
    )


class EndToEndEvaluator:
    """Scores generation on the ranked context saved by the retrieval stage.

    retrieval maps a row's query_id to the served recipe ids, and
    retrieval_arms maps each retriever arm to its full ranked recipe list per
    row. An arm is a hit when any ground-truth recipe is anywhere in its list.
    The served recipes are also scored by tag vector: a served recipe is
    tag-matched when its vector equals that of a ground-truth recipe, and the
    count in the served window is reported without being a pass condition.
    The evaluator resolves the served ids against the corpus and gives the
    generator the same prompt and the judge the same context the service
    would. The judge answers the fixed binary rubric twice per row.
    """

    def __init__(
        self,
        prompt_builder,
        generator,
        judge,
        recipes_by_id: dict[int, dict],
        retrieval: dict[str, Sequence[int]],
        retrieval_arms: dict[str, dict[str, Sequence[int]]],
        recipe_tags: dict[int, tuple],
        k: int = 3,
        judge_calls: int = 2,
    ):
        self.prompt_builder = prompt_builder
        self.generator = generator
        self.judge = judge
        self.recipes_by_id = recipes_by_id
        self.retrieval = retrieval
        self.retrieval_arms = retrieval_arms
        self.recipe_tags = recipe_tags
        self.k = k
        self.judge_calls = judge_calls

    def evaluate(self, rows: Sequence[dict]) -> dict:
        """Score every row and aggregate over the slice and query type."""
        missing = [
            self._row_key(row) for row in rows
            if self._row_key(row) not in self.retrieval
        ]
        if missing:
            raise ValueError(
                "retrieval artifact has no served ids for "
                f"{len(missing)} rows, first: {missing[0]!r}"
            )
        for arm, rankings in self.retrieval_arms.items():
            missing_arm = [
                self._row_key(row) for row in rows
                if self._row_key(row) not in rankings
            ]
            if missing_arm:
                raise ValueError(
                    f"retrieval artifact has no {arm} ids for "
                    f"{len(missing_arm)} rows, first: {missing_arm[0]!r}"
                )

        per_row = [self._evaluate_row(row) for row in rows]
        query_types = sorted({row.get("query_type") for row in per_row})
        return {
            "per_row": per_row,
            "slice": self._aggregate(per_row),
            "query_type": {
                query_type: self._aggregate(
                    [r for r in per_row if r["query_type"] == query_type]
                )
                for query_type in query_types
            },
        }

    @staticmethod
    def _row_key(row: dict) -> str:
        """The key a row's ranked ids are stored under."""
        return row["query_id"] if row.get("query_id") is not None else row["query"]

    def _budgeted_texts(self, texts: Sequence[str]) -> list[str]:
        """The texts the prompt builder will keep under its token budget."""
        return budget_texts(
            texts,
            self.prompt_builder.tokenizer,
            self.prompt_builder.max_context_tokens,
        )

    def _tag_vector(self, recipe_id: int) -> tuple:
        """The tag vector for a recipe, refusing an id the tags lack."""
        try:
            return self.recipe_tags[recipe_id]
        except KeyError:
            raise ValueError(
                f"recipe {recipe_id} has no tag vector in the tags file"
            ) from None

    def _evaluate_row(self, row: dict) -> dict:
        key = self._row_key(row)
        query = row["query"]
        ranked_ids = list(self.retrieval[key])[: self.k]

        recipes = [
            self.recipes_by_id[rid]
            for rid in ranked_ids
            if rid in self.recipes_by_id
        ]
        missing = [
            rid for rid in ranked_ids if rid not in self.recipes_by_id
        ]
        if missing:
            logger.warning(
                "row has retrieved ids missing from the corpus: %s", missing
            )

        texts = [recipe_to_string(recipe) for recipe in recipes]
        included = self._budgeted_texts(texts)
        context = "\n\n".join(included)

        system, user = self.prompt_builder.build_prompt_from_recipes(
            query=query,
            recipes=recipes,
        )
        response = self.generator.generate(system, user)

        flags = structural_checks(response, texts)

        verdicts = [
            self.judge.score_rubric(query, context, response)
            for _ in range(self.judge_calls)
        ]
        items = rubric_judgment(verdicts)

        ground_truth = set(row["recipe_ids"])
        ground_truth_vectors = {
            self._tag_vector(recipe_id) for recipe_id in ground_truth
        }
        tag_matched = sum(
            1
            for recipe_id in ranked_ids
            if recipe_id in self.recipes_by_id
            and self._tag_vector(recipe_id) in ground_truth_vectors
        )
        retriever_hits = {
            arm: bool(ground_truth & set(rankings[key]))
            for arm, rankings in self.retrieval_arms.items()
        }

        return {
            "query_id": row.get("query_id"),
            "query": query,
            "query_type": row.get("query_type"),
            "recipe_ids": list(row["recipe_ids"]),
            "retrieved_recipe_ids": ranked_ids,
            "missing_recipe_ids": missing,
            "retriever_hits": retriever_hits,
            "served": len(ranked_ids),
            "tag_matched": tag_matched,
            "context_truncated": len(included) < len(texts),
            "generated": response,
            "structural": flags,
            "rubric": items,
            "request_pass": items_pass(items, REQUEST_ITEMS),
            "context_pass": items_pass(items, CONTEXT_ITEMS),
            "rubric_judge": [
                v.model_dump() if v else None for v in verdicts
            ],
        }

    @classmethod
    def _aggregate(cls, rows: Sequence[dict]) -> dict:
        """Retriever hit rates, tag counts, item pass rates and summary passes."""
        result: dict[str, float | int] = {"rows": len(rows)}
        if not rows:
            return result

        for arm in sorted(rows[0]["retriever_hits"]):
            hits = [
                1.0 if row["retriever_hits"][arm] else 0.0 for row in rows
            ]
            result[f"retrieval.{arm}.rows"] = len(rows)
            result[f"retrieval.{arm}.hits"] = int(sum(hits))
            result[f"retrieval.{arm}.hit_rate"] = mean(hits)

        result["retrieval.rerank.served"] = sum(
            row["served"] for row in rows
        )
        result["retrieval.rerank.tag_matched"] = sum(
            row["tag_matched"] for row in rows
        )
        result["retrieval.rerank.mean_tag_matched_per_query"] = mean(
            [float(row["tag_matched"]) for row in rows]
        )
        for count in (0, 1, 2):
            result[f"retrieval.rerank.queries_{count}"] = sum(
                1 for row in rows if row["tag_matched"] == count
            )

        for item_id in RUBRIC_ITEM_IDS:
            passes = [
                1.0 if row["rubric"][item_id]["pass"] else 0.0
                for row in rows
                if row["rubric"][item_id]["pass"] is not None
            ]
            if passes:
                result[f"rubric.{item_id}.pass_rate"] = sum(passes) / len(passes)
            disagreements = [
                row["rubric"][item_id]["disagreement"]
                for row in rows
                if row["rubric"][item_id]["disagreement"] is not None
            ]
            if disagreements:
                result[f"rubric.{item_id}.disagreement"] = (
                    sum(disagreements) / len(disagreements)
                )

        for name in ("request_pass", "context_pass"):
            values = [
                1.0 if row[name] else 0.0
                for row in rows
                if row[name] is not None
            ]
            if values:
                result[f"{name}_rate"] = sum(values) / len(values)

        result["structure_pass_rate"] = (
            sum(1 for row in rows if row["structural"]["structure_pass"])
            / len(rows)
        )
        flag_names = [
            name for name in rows[0]["structural"] if name != "structure_pass"
        ]
        for name in flag_names:
            result[f"flag.{name}"] = (
                sum(1 for row in rows if row["structural"][name]) / len(rows)
            )
        return result
