import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from sqlalchemy import insert, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from eval_platform import models
from eval_platform.comparison import (
    CaseScores,
    ComparisonError,
    compare_runs,
    compare_scores,
)
from eval_platform.datasets import import_dataset
from eval_platform.gate import GateConfig, GateConfigError, check_gate, load_gate
from eval_platform.models import Output, Run, Score, Target
from eval_platform.scoring import save_scorer

GATE = GateConfig(max_drop=0.02, critical_tag="critical")


def cases(
    before: Sequence[float | None], after: Sequence[float | None], *tags: str
) -> list[CaseScores]:
    return [
        CaseScores(id, frozenset(tags), old, new)
        for id, (old, new) in enumerate(zip(before, after, strict=True))
    ]


def drop_some(worse: int, total: int) -> list[CaseScores]:
    """A perfect baseline, and a new run that fails the first few cases."""
    return cases([1.0] * total, [0.0] * worse + [1.0] * (total - worse))


@given(st.lists(st.floats(0, 5), min_size=1, max_size=20))
def test_same_scores_give_zero_and_pass(scores: list[float]) -> None:
    comparison = compare_scores(cases(scores, scores, "critical"))

    overall = comparison.overall
    assert (overall.mean, overall.low, overall.high) == (0, 0, 0)
    assert comparison.regressions == []
    result = check_gate(comparison, GATE)
    assert result.passed and result.warnings == []


def test_planted_drop_of_5_points_fails() -> None:
    comparison = compare_scores(drop_some(10, 200))

    assert comparison.overall.mean == pytest.approx(-0.05)
    # Close to the textbook -0.05 +/- 1.96 x sqrt(0.05 x 0.95 / 200).
    assert comparison.overall.low == pytest.approx(-0.080, abs=0.01)
    assert comparison.overall.high == pytest.approx(-0.020, abs=0.01)
    [failure] = check_gate(comparison, GateConfig(max_drop=0.02)).failures
    assert "-0.050" in failure


def test_same_drop_on_few_cases_is_inconclusive() -> None:
    result = check_gate(compare_scores(drop_some(1, 20)), GateConfig(max_drop=0.02))

    assert result.passed
    [warning] = result.warnings
    assert "inconclusive" in warning


@pytest.mark.parametrize(("limit", "passed"), [(0.05, True), (0.049, False)])
def test_only_a_drop_past_the_limit_fails(limit: float, passed: bool) -> None:
    comparison = compare_scores(drop_some(50, 1000))

    assert check_gate(comparison, GateConfig(max_drop=limit)).passed is passed


def test_rounding_does_not_break_the_limit() -> None:
    comparison = compare_scores(cases([1.0] * 10, [0.98] * 10))

    assert check_gate(comparison, GateConfig(max_drop=0.02)).passed


def test_improvement_passes() -> None:
    comparison = compare_scores(cases([0.0] * 50, [1.0] * 50))

    result = check_gate(comparison, GateConfig(max_drop=0))
    assert result.passed and result.warnings == []


def test_one_worse_critical_case_fails_even_if_the_mean_rises() -> None:
    better = [CaseScores(id, frozenset(), 0.0, 1.0) for id in range(1, 100)]
    worse = CaseScores(100, frozenset({"critical", "maths"}), 1.0, 0.9)
    comparison = compare_scores([*better, worse])

    assert comparison.overall.mean > 0
    assert check_gate(comparison, GATE).failures == [
        "'critical' cases got worse: [100]"
    ]
    assert check_gate(comparison, GateConfig(max_drop=0.02)).passed


def test_critical_tag_that_matches_nothing_warns() -> None:
    result = check_gate(compare_scores(cases([1.0], [1.0], "Critical")), GATE)

    assert result.passed
    assert result.warnings == ["no compared case is tagged 'critical'"]


def test_missing_scores_fail_the_gate() -> None:
    comparison = compare_scores(
        cases([1.0, 0.0, None, None], [1.0, None, 1.0, None], "critical")
    )

    # The case the new run lost scored 0, so leaving it out would look like progress.
    assert comparison.overall.mean == 0
    assert (comparison.only_before, comparison.only_after) == ([1], [2])
    assert comparison.unscored == 1
    assert len(check_gate(comparison, GATE).failures) == 2


def test_breakdown_by_tag_and_order_of_regressions() -> None:
    comparison = compare_scores(
        [
            CaseScores(1, frozenset({"maths"}), 1.0, 0.5),
            CaseScores(2, frozenset({"maths", "hard"}), 1.0, 0.0),
            CaseScores(3, frozenset({"code"}), 0.0, 1.0),
            CaseScores(4, frozenset(), 1.0, 0.5),
        ]
    )

    assert {tag: (c.cases, c.mean) for tag, c in comparison.by_tag.items()} == {
        "code": (1, 1.0),
        "hard": (1, -1.0),
        "maths": (2, -0.75),
    }
    assert [case.case_number for case in comparison.regressions] == [2, 1, 4]


def test_noise_alone_rarely_fails_the_gate() -> None:
    # No real change: each case passes 80% of the time in both runs.
    rng = random.Random(1)

    def run() -> list[float]:
        return [float(rng.random() < 0.8) for _ in range(100)]

    alarms = sum(
        not check_gate(
            compare_scores(cases(run(), run())), GateConfig(max_drop=0.02)
        ).passed
        for _ in range(200)
    )
    assert alarms <= 12  # expect about 2.5% of 200


def test_load_gate(tmp_path: Path) -> None:
    file = tmp_path / "gate.yaml"
    file.write_text("max_drop: 0.02\ncritical_tag: critical\n")

    assert load_gate(file) == GATE


@pytest.mark.parametrize(
    "text",
    [
        "",
        "critical_tag: critical",
        "max_drop: -0.02",
        "max_drop: .nan",
        "max_drop: '0.02'",
        "max_drop: 0.02\ncritical_tags: typo",
        "max_drop: [",
        "!!python/object/apply:os.getcwd []",
    ],
)
def test_wrong_gate_files_are_refused(tmp_path: Path, text: str) -> None:
    file = tmp_path / "gate.yaml"
    file.write_text(text)

    with pytest.raises(GateConfigError, match=r"gate\.yaml"):
        load_gate(file)


async def add_run(
    engine: AsyncEngine, rows: list[dict[str, Any]], scores: list[float | None]
) -> int:
    """Save a finished run. A score of None leaves out the output, as a crash would."""
    async with AsyncSession(engine) as session, session.begin():
        version = (await import_dataset(session, "d", rows)).version_id
        target_id = await session.scalar(select(Target.id))
        if target_id is None:
            target_id = await session.scalar(
                insert(Target)
                .values(name="t", model="m", prompt_template="", params={})
                .returning(Target.id)
            )
        run_id: int | None = await session.scalar(
            insert(Run)
            .values(dataset_version_id=version, target_id=target_id)
            .returning(Run.id)
        )
        assert run_id is not None
        conn = await session.connection()
        scorer_id = await save_scorer(conn, "s", "1", {})
        other_id = await save_scorer(conn, "other", "1", {})
        case_ids = await session.scalars(
            select(models.TestCase.id)
            .where(models.TestCase.dataset_version_id == version)
            .order_by(models.TestCase.position)
        )
        for case_id, value in zip(case_ids.all(), scores, strict=True):
            if value is None:
                continue
            output_id = await session.scalar(
                insert(Output)
                .values(run_id=run_id, test_case_id=case_id, text="", latency_ms=1)
                .returning(Output.id)
            )
            await session.execute(
                insert(Score),
                [
                    {
                        "output_id": output_id,
                        "scorer_id": scorer,
                        "value": score,
                        "details": {},
                    }
                    for scorer, score in ((scorer_id, value), (other_id, 9.0))
                ],
            )
    return run_id


ROWS: list[dict[str, Any]] = [
    {"q": 1, "tags": ["critical", "easy"]},
    {"q": 2, "category": "maths"},
    {"q": 3, "tags": None},
    {"q": 4},
]


@pytest.mark.anyio
async def test_compare_runs(engine: AsyncEngine) -> None:
    old = await add_run(engine, ROWS, [1.0, 0.5, 0.0, 1.0])
    new = await add_run(engine, ROWS, [0.0, 1.0, 0.0, None])

    comparison = await compare_runs(engine, old, new, scorer_id=1)

    assert comparison.overall.cases == 3
    assert comparison.overall.mean == pytest.approx(-0.5 / 3)
    assert {tag: c.mean for tag, c in comparison.by_tag.items()} == {
        "critical": -1.0,
        "easy": -1.0,
        "maths": 0.5,
    }
    [worse] = comparison.regressions
    assert (worse.case_number, worse.before, worse.after) == (1, 1.0, 0.0)
    assert (comparison.only_before, comparison.only_after) == ([4], [])

    same = await compare_runs(engine, old, old, scorer_id=1)
    assert same.overall.mean == same.overall.low == same.overall.high == 0
    assert check_gate(same, GATE).passed


@pytest.mark.anyio
async def test_runs_that_cannot_be_compared(engine: AsyncEngine) -> None:
    first = await add_run(engine, ROWS, [1.0] * 4)
    other_version = await add_run(engine, ROWS[:3], [1.0] * 3)
    bad_tags = await add_run(engine, [{"tags": "critical"}], [1.0])

    with pytest.raises(ComparisonError, match="different dataset versions"):
        await compare_runs(engine, first, other_version, scorer_id=1)
    with pytest.raises(ComparisonError, match="run 999 doesn't exist"):
        await compare_runs(engine, first, 999, scorer_id=1)
    with pytest.raises(ComparisonError, match="score both"):
        await compare_runs(engine, first, first, scorer_id=999)
    with pytest.raises(ComparisonError, match="list of strings"):
        await compare_runs(engine, bad_tags, bad_tags, scorer_id=1)
