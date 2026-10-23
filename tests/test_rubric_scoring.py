from src.evaluation.generator_evaluator import RubricItemVerdict, RubricVerdict
from src.evaluation.scoring import (
    CONTEXT_ITEMS,
    REQUEST_ITEMS,
    items_pass,
    rubric_judgment,
)


def _verdict(**answers):
    return RubricVerdict(
        verdicts=[
            RubricItemVerdict(id=item_id, answer=answer)
            for item_id, answer in answers.items()
        ]
    )


def test_item_passes_only_when_every_call_says_yes():
    items = rubric_judgment(
        [
            _verdict(G1="YES", G2="YES", G3="YES", G4="YES"),
            _verdict(G1="YES", G2="YES", G3="YES", G4="YES"),
        ]
    )

    assert items["G1"]["pass"] is True
    assert items["G1"]["disagreement"] is False
    assert items_pass(items, REQUEST_ITEMS) is True
    assert items_pass(items, CONTEXT_ITEMS) is True


def test_a_split_between_calls_is_a_fail_and_a_disagreement():
    items = rubric_judgment(
        [
            _verdict(G1="YES", G2="YES", G3="YES", G4="YES"),
            _verdict(G1="NO", G2="YES", G3="YES", G4="YES"),
        ]
    )

    assert items["G1"]["pass"] is False
    assert items["G1"]["disagreement"] is True
    assert items_pass(items, REQUEST_ITEMS) is False


def test_failed_calls_are_skipped():
    items = rubric_judgment(
        [None, _verdict(G1="YES", G2="YES", G3="YES", G4="YES")]
    )

    assert items["G1"]["pass"] is True
    assert items["G1"]["disagreement"] is False


def test_an_item_with_no_verdict_is_unknown():
    items = rubric_judgment([_verdict(G1="YES", G2="YES")])

    assert items["G3"]["pass"] is None
    assert items["G3"]["disagreement"] is None
    assert items_pass(items, CONTEXT_ITEMS) is None
    assert items_pass(items, REQUEST_ITEMS) is True


def test_all_failed_calls_leave_every_item_unknown():
    items = rubric_judgment([None, None])

    assert all(item["pass"] is None for item in items.values())
    assert items_pass(items, REQUEST_ITEMS) is None
