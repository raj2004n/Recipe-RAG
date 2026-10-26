import pytest

from src.evaluation.end_to_end_evaluator import (
    EndToEndEvaluator,
    read_jsonl,
    tag_vector,
)
from src.evaluation.generator_evaluator import RubricItemVerdict, RubricVerdict


WELL_FORMED = (
    "Beef Curry Sausage Patties\n"
    "Servings: 4\n"
    "\n"
    "Ingredients\n"
    "- 500 g beef mince\n"
    "- 1 egg\n"
    "- 2 garlic cloves, minced\n"
    "- 1 tbsp curry powder\n"
    "\n"
    "Instructions\n"
    "1. Mix the mince, egg, garlic, and curry powder in a bowl.\n"
    "2. Shape into eight patties with wet hands.\n"
    "3. Pan-fry for 3 minutes per side until browned and cooked through.\n"
    "\n"
    "Note: the curry powder replaces the sage; keep the thyme so the\n"
    "patties still taste like the original.\n"
)


class _Tokenizer:
    def encode(self, text):
        return text.split()


class _PromptBuilder:
    def __init__(self, max_context_tokens=2000):
        self.tokenizer = _Tokenizer()
        self.max_context_tokens = max_context_tokens

    def build_prompt_from_recipes(self, query, recipes):
        return "system", "user: " + query


class _Generator:
    def generate(self, system, user):
        return WELL_FORMED


class _StubJudge:
    """Returns queued rubric verdicts, one per call, in order."""

    def __init__(self, verdicts):
        self._verdicts = list(verdicts)
        self.calls = []

    def score_rubric(self, query, context, response):
        self.calls.append((query, context, response))
        return self._verdicts.pop(0)


def _verdict(**answers):
    return RubricVerdict(
        verdicts=[
            RubricItemVerdict(id=item_id, answer=answer)
            for item_id, answer in answers.items()
        ]
    )


def _all_yes():
    return _verdict(G1="YES", G2="YES", G3="YES", G4="YES")


def _recipe(recipe_id):
    return {
        "recipe_id": recipe_id,
        "recipe_name": f"Recipe {recipe_id}",
        "ingredient_groups": [
            {"ingredients": [{"name": "beef", "amount": "500", "unit": "g"}]}
        ],
        "instruction_groups": [
            {"instructions": ["Mix everything", "Fry the patties"]}
        ],
    }


def _row(query_id="q1", query_type="semantic", recipe_ids=(1, 2, 3)):
    return {
        "query_id": query_id,
        "query": f"request {query_id}",
        "query_type": query_type,
        "recipe_ids": list(recipe_ids),
    }


def _tags():
    return {rid: (f"tag-{rid}",) for rid in (1, 2, 3, 7, 99)}


def _evaluator(
    retrieval,
    judge,
    retrieval_arms=None,
    recipe_tags=None,
    max_context_tokens=2000,
    k=2,
):
    arms = (
        {"dense": retrieval, "sparse": retrieval}
        if retrieval_arms is None
        else retrieval_arms
    )
    tags = _tags() if recipe_tags is None else recipe_tags
    return EndToEndEvaluator(
        prompt_builder=_PromptBuilder(max_context_tokens),
        generator=_Generator(),
        judge=judge,
        recipes_by_id={rid: _recipe(rid) for rid in (1, 2, 3, 7, 99)},
        retrieval=retrieval,
        retrieval_arms=arms,
        recipe_tags=tags,
        k=k,
        judge_calls=2,
    )


def test_context_is_the_saved_ranked_window_not_the_ground_truth():
    judge = _StubJudge([_all_yes(), _all_yes()])
    row = _evaluator({"q1": [3, 7]}, judge).evaluate([_row()])["per_row"][0]

    assert row["retrieved_recipe_ids"] == [3, 7]
    assert row["recipe_ids"] == [1, 2, 3]
    context = judge.calls[0][1]
    assert "Recipe Name: Recipe 3" in context
    assert "Recipe Name: Recipe 7" in context
    assert "Recipe Name: Recipe 1" not in context


def test_retriever_hit_uses_the_full_list_not_the_served_window():
    judge = _StubJudge([_all_yes(), _all_yes()])
    row = _evaluator(
        {"q1": [7, 99]},
        judge,
        retrieval_arms={
            "dense": {"q1": [7, 99, 3]},
            "sparse": {"q1": [7, 99]},
        },
    ).evaluate([_row()])["per_row"][0]

    assert row["retriever_hits"] == {"dense": True, "sparse": False}


def test_request_and_context_pass_follow_the_items():
    judge = _StubJudge(
        [
            _verdict(G1="YES", G2="NO", G3="YES", G4="YES"),
            _verdict(G1="YES", G2="NO", G3="YES", G4="YES"),
        ]
    )
    row = _evaluator({"q1": [3, 7]}, judge).evaluate([_row()])["per_row"][0]

    assert row["rubric"]["G2"]["pass"] is False
    assert row["request_pass"] is False
    assert row["context_pass"] is True


def test_split_verdict_fails_the_item_and_records_disagreement():
    judge = _StubJudge(
        [
            _verdict(G1="YES", G2="YES", G3="YES", G4="YES"),
            _verdict(G1="NO", G2="YES", G3="YES", G4="YES"),
        ]
    )
    row = _evaluator({"q1": [3, 7]}, judge).evaluate([_row()])["per_row"][0]

    assert row["rubric"]["G1"]["pass"] is False
    assert row["rubric"]["G1"]["disagreement"] is True
    assert row["request_pass"] is False


def test_retriever_hit_rates_are_aggregated_per_arm():
    judge = _StubJudge([_all_yes() for _ in range(4)])
    rows = [_row("q1"), _row("q2")]
    result = _evaluator(
        {"q1": [7, 99], "q2": [7, 99]},
        judge,
        retrieval_arms={
            "dense": {"q1": [3], "q2": [1]},
            "sparse": {"q1": [7], "q2": [3]},
        },
    ).evaluate(rows)

    assert result["slice"]["retrieval.dense.rows"] == 2
    assert result["slice"]["retrieval.dense.hits"] == 2
    assert result["slice"]["retrieval.dense.hit_rate"] == pytest.approx(1.0)
    assert result["slice"]["retrieval.sparse.hits"] == 1
    assert result["slice"]["retrieval.sparse.hit_rate"] == pytest.approx(0.5)
    assert "retrieval_hit_rate" not in result["slice"]
    assert "retrieval_hit" not in result


def test_tag_match_credits_a_served_recipe_with_matching_tags():
    tags = {1: ("a",), 2: ("b",), 3: ("c",), 7: ("c",), 99: ("z",)}
    judge = _StubJudge([_all_yes() for _ in range(4)])
    result = _evaluator(
        {"q1": [7, 99], "q2": [3, 7]},
        judge,
        retrieval_arms={"dense": {"q1": [], "q2": []}},
        recipe_tags=tags,
    ).evaluate([_row("q1"), _row("q2")])

    per_row = {row["query_id"]: row for row in result["per_row"]}
    assert per_row["q1"]["tag_matched"] == 1
    assert per_row["q2"]["tag_matched"] == 2
    assert result["slice"]["retrieval.rerank.served"] == 4
    assert result["slice"]["retrieval.rerank.tag_matched"] == 3
    assert result["slice"]["retrieval.rerank.mean_tag_matched_per_query"] == pytest.approx(1.5)
    assert result["slice"]["retrieval.rerank.queries_0"] == 0
    assert result["slice"]["retrieval.rerank.queries_1"] == 1
    assert result["slice"]["retrieval.rerank.queries_2"] == 1


def test_tag_vector_sorts_list_fields_and_keeps_field_order():
    record = {
        "course": "main",
        "format": "bake",
        "main_ingredient": "beef",
        "methods": ["fry", "bake"],
        "served_temperature": "hot",
        "occasions": ["party", "weeknight"],
        "dietary": [],
    }

    assert tag_vector(record) == (
        "main",
        "bake",
        "beef",
        ("bake", "fry"),
        "hot",
        ("party", "weeknight"),
        (),
    )


def test_missing_tag_vector_raises():
    judge = _StubJudge([_all_yes(), _all_yes()])
    with pytest.raises(ValueError, match="has no tag vector"):
        _evaluator(
            {"q1": [3]},
            judge,
            recipe_tags={3: ("c",)},
        ).evaluate([_row()])


def test_pass_rates_and_item_rates_are_aggregated():
    judge = _StubJudge(
        [
            _verdict(G1="YES", G2="YES", G3="YES", G4="NO"),
            _verdict(G1="YES", G2="YES", G3="YES", G4="NO"),
        ]
    )
    result = _evaluator({"q1": [3, 7]}, judge).evaluate([_row()])

    assert result["slice"]["rubric.G4.pass_rate"] == 0.0
    assert result["slice"]["rubric.G3.pass_rate"] == 1.0
    assert result["slice"]["request_pass_rate"] == pytest.approx(1.0)
    assert result["slice"]["context_pass_rate"] == 0.0


def test_context_truncation_uses_the_same_budget_as_the_prompt():
    judge = _StubJudge([_all_yes(), _all_yes()])
    row = _evaluator(
        {"q1": [3, 7]}, judge, max_context_tokens=8
    ).evaluate([_row()])["per_row"][0]

    assert row["context_truncated"] is True


def test_retrieved_id_missing_from_the_corpus_is_recorded_and_skipped():
    judge = _StubJudge([_all_yes(), _all_yes()])
    row = _evaluator({"q1": [3, 1234]}, judge).evaluate([_row()])["per_row"][0]

    assert row["missing_recipe_ids"] == [1234]
    assert row["retrieved_recipe_ids"] == [3, 1234]
    assert "Recipe Name: Recipe 3" in judge.calls[0][1]


def test_missing_retrieval_key_raises():
    judge = _StubJudge([])
    with pytest.raises(ValueError, match="no served ids"):
        _evaluator({}, judge).evaluate([_row()])


def test_missing_retriever_arm_key_raises():
    judge = _StubJudge([])
    with pytest.raises(ValueError, match="no sparse ids"):
        _evaluator(
            {"q1": [3]},
            judge,
            retrieval_arms={"dense": {"q1": [3]}, "sparse": {}},
        ).evaluate([_row()])


class _CountingGenerator:
    def __init__(self):
        self.calls = 0

    def generate(self, system, user):
        self.calls += 1
        return WELL_FORMED


def test_resume_reuses_stored_answers_and_judged_rows(tmp_path):
    answers = tmp_path / "answers.jsonl"
    rows = [_row("q1"), _row("q2")]
    retrieval = {"q1": [3, 7], "q2": [3, 7]}
    first = _evaluator(
        retrieval, _StubJudge([_all_yes() for _ in range(4)])
    ).evaluate(rows, answers_path=answers)

    generator = _CountingGenerator()
    judge = _StubJudge([_all_yes(), _all_yes()])
    resumed = EndToEndEvaluator(
        prompt_builder=_PromptBuilder(),
        generator=generator,
        judge=judge,
        recipes_by_id={rid: _recipe(rid) for rid in (1, 2, 3, 7, 99)},
        retrieval=retrieval,
        retrieval_arms={"dense": retrieval, "sparse": retrieval},
        recipe_tags=_tags(),
        k=2,
        judge_calls=2,
    ).evaluate(rows, answers_path=answers, judged=first["per_row"][:1])

    assert generator.calls == 0
    assert len(judge.calls) == 2
    assert resumed["slice"]["rows"] == 2
    assert resumed["per_row"][0] == first["per_row"][0]
    assert resumed["per_row"][1]["query_id"] == "q2"


def test_read_jsonl_drops_a_partial_trailing_line(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"query_id": "q1"}\n{"query_id": "q2"')

    assert read_jsonl(path) == [{"query_id": "q1"}]
    assert path.read_text() == '{"query_id": "q1"}\n'


def test_read_jsonl_refuses_a_malformed_complete_line(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"query_id": "q1"}\nnot json\n')

    with pytest.raises(ValueError, match="malformed line 2"):
        read_jsonl(path)
