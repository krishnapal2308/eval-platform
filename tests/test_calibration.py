import math
import random
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession
from test_judge import FAST, ScriptedJudge, human_row

from eval_platform.calibration import (
    FLIP,
    CalibrationPair,
    Verdicts,
    agreement,
    bootstrap_interval,
    clear_wins,
    cohen_kappa,
    human_verdicts,
    load_pairs,
    majority,
)
from eval_platform.judge import judge_pairs
from eval_platform.mt_bench import import_answers, import_human_votes, sample_pairs

labels = st.sampled_from(["a", "b", "tie"])
verdicts = st.lists(st.tuples(labels, labels), min_size=1)


@pytest.mark.parametrize(
    ("votes", "expected"),
    [
        (["a"], "a"),
        (["a", "b", "a"], "a"),
        (["tie", "tie", "b"], "tie"),
        (["a", "b"], None),
        (["a", "a", "b", "b", "tie"], None),
    ],
)
def test_majority(votes: list[str], expected: str | None) -> None:
    assert majority(votes) == expected


def test_kappa_by_hand() -> None:
    # Agree on 7 of 10. With no ties and both labels counted equally, luck gives 0.5.
    mixed = [("a", "a")] * 4 + [("b", "b")] * 3 + [("a", "b")] * 2 + [("b", "a")]
    assert agreement(mixed) == 0.7
    assert cohen_kappa(mixed) == pytest.approx((0.7 - 0.5) / (1 - 0.5))

    # The judge says tie 5 times in 10 and people 2 in 10; they agree on 5.
    ties = [("tie", "tie")] + [("tie", "a")] * 4 + [("a", "tie")] + [("b", "b")] * 4
    # Judge: tie .5, a .25, b .25. People: tie .2, a .4, b .4.
    luck = 0.5 * 0.2 + 0.25 * 0.4 + 0.25 * 0.4
    assert agreement(ties) == 0.5
    assert cohen_kappa(ties) == pytest.approx((0.5 - luck) / (1 - luck))


def test_kappa_exposes_a_judge_that_ignores_the_answers() -> None:
    # 80% agreement looks good, but always saying "tie" earns it without judging.
    always_tie = [("tie", "tie")] * 8 + [("tie", "a"), ("tie", "b")]
    assert agreement(always_tie) == 0.8
    assert cohen_kappa(always_tie) == pytest.approx(0)


@given(verdicts, st.randoms(use_true_random=False))
def test_kappa_ignores_which_answer_is_called_a(
    pairs: Verdicts, rng: random.Random
) -> None:
    renamed = [(FLIP[x], FLIP[y]) if rng.random() < 0.5 else (x, y) for x, y in pairs]
    assert cohen_kappa(renamed) == pytest.approx(cohen_kappa(pairs), nan_ok=True)


@given(verdicts)
def test_kappa_is_at_most_agreement_and_symmetric(pairs: Verdicts) -> None:
    kappa = cohen_kappa(pairs)
    if not math.isnan(kappa):
        assert kappa <= agreement(pairs) + 1e-9
    swapped = [(y, x) for x, y in pairs]
    assert cohen_kappa(swapped) == pytest.approx(kappa, nan_ok=True)


def test_nothing_to_measure() -> None:
    assert math.isnan(agreement([]))
    assert math.isnan(cohen_kappa([]))
    assert math.isnan(cohen_kappa([("tie", "tie")]))
    assert clear_wins([("a", "tie"), ("tie", "b"), ("a", "b")]) == [("a", "b")]


def make_pair(case_id: int, right: bool) -> CalibrationPair:
    return CalibrationPair(case_id, ("a",), {1: "a" if right else "b"}, 0)


def share_right(pairs: list[CalibrationPair]) -> float:
    return sum(pair.judged[1] == pair.human for pair in pairs) / len(pairs)


def test_interval_surrounds_the_value_and_narrows_with_more_questions() -> None:
    def width(questions: int) -> float:
        pairs = [make_pair(id, right=id % 4 != 0) for id in range(questions)]
        low, high = bootstrap_interval(pairs, share_right)
        assert low < 0.75 < high
        return high - low

    # Close to the textbook 2 x 1.96 x sqrt(0.75 x 0.25 / n).
    assert width(100) == pytest.approx(0.17, abs=0.03)
    assert width(400) == pytest.approx(0.085, abs=0.02)


def test_repeating_a_question_adds_no_certainty() -> None:
    once = [make_pair(id, right=id % 4 != 0) for id in range(100)]
    low, high = bootstrap_interval(once, share_right)
    assert bootstrap_interval(once * 5, share_right) == pytest.approx((low, high))


def voted(row: dict[str, Any], rater: str, winner: str) -> dict[str, Any]:
    return {**row, "judge": rater, "winner": winner, "turn": 1}


@pytest.mark.anyio
async def test_votes_and_verdicts_line_up(engine: AsyncEngine) -> None:
    longer_b, longer_a = human_row(0, "x", "xxx"), human_row(1, "xxx", "x")
    # The same models the other way round: a vote must still name the right answer.
    swapped = {
        **longer_a,
        "model_a": longer_a["model_b"],
        "model_b": longer_a["model_a"],
        "conversation_a": longer_a["conversation_b"],
        "conversation_b": longer_a["conversation_a"],
    }
    rows = [
        voted(longer_b, "r1", "model_b"),
        voted(longer_b, "r2", "tie"),
        voted(longer_b, "r1", "model_a"),  # second vote by r1: ignored
        voted(longer_b, "r3", "model_b"),
        voted(swapped, "r1", "model_b"),
        {**voted(longer_a, "r2", "model_b"), "turn": 2},  # second turn: ignored
    ]
    async with AsyncSession(engine) as session, session.begin():
        ids = await import_answers(session, rows)
        for _ in range(2):  # importing again changes nothing
            await import_human_votes(session, rows, ids)
    output_pairs = [(ids[q, a], ids[q, b]) for q, a, b in sample_pairs(rows)]
    summary = await judge_pairs(engine, ScriptedJudge("longer"), output_pairs, FAST)

    wanted = {(min(pair), max(pair)) for pair in output_pairs}
    pairs = await load_pairs(engine, [summary.scorer_id], wanted)

    assert len(pairs) == 2
    for pair in pairs:
        longer = "a" if pair.a_longer_by > 0 else "b"
        assert pair.judged == {summary.scorer_id: longer}
        assert pair.human == longer
    assert sorted(len(pair.votes) for pair in pairs) == [1, 3]
    assert len(human_verdicts(pairs)) == 3
    # A pair that one of the judges hasn't judged is left out.
    assert await load_pairs(engine, [summary.scorer_id, 999], wanted) == []
