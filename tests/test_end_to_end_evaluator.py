import pytest

from src.evaluation.end_to_end_evaluator import EndToEndEvaluator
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


def _evaluator(retrieval, judge, max_context_tokens=2000, k=2):
    return EndToEndEvaluator(
        prompt_builder=_PromptBuilder(max_context_tokens),
        generator=_Generator(),
        judge=judge,
        recipes_by_id={rid: _recipe(rid) for rid in (1, 2, 3, 7, 99)},
        retrieval=retrieval,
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


def test_retrieval_hit_when_any_ground_truth_id_is_in_the_window():
    judge = _StubJudge([_all_yes(), _all_yes()])
    row = _evaluator({"q1": [3, 7]}, judge).evaluate([_row()])["per_row"][0]

    assert row["retrieval_hit"] is True


def test_retrieval_miss_when_no_ground_truth_id_is_in_the_window():
    judge = _StubJudge([_all_yes(), _all_yes()])
    row = _evaluator({"q1": [7, 99]}, judge).evaluate([_row()])["per_row"][0]

    assert row["retrieval_hit"] is False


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


def test_hit_split_includes_both_buckets_and_counts_sum():
    judge = _StubJudge(
        [
            _all_yes(), _all_yes(),
            _all_yes(), _all_yes(),
        ]
    )
    rows = [_row("q1"), _row("q2")]
    result = _evaluator({"q1": [3, 7], "q2": [7, 99]}, judge).evaluate(rows)

    assert result["slice"]["rows"] == 2
    assert result["slice"]["retrieval_hit_rate"] == pytest.approx(0.5)
    assert result["retrieval_hit"]["hit"]["rows"] == 1
    assert result["retrieval_hit"]["miss"]["rows"] == 1
    assert result["retrieval_hit"]["hit"]["request_pass_rate"] == pytest.approx(1.0)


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
    with pytest.raises(ValueError, match="no ranked ids"):
        _evaluator({}, judge).evaluate([_row()])
