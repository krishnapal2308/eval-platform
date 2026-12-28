from typing import Any

import pytest
from conftest import run_query
from sqlalchemy import insert, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from eval_platform import models, scorers
from eval_platform.datasets import import_dataset
from eval_platform.models import Output, Run, Target
from eval_platform.scorers import ScoreResult, ScoringError, scorer
from eval_platform.scoring import score_run

pytestmark = pytest.mark.anyio

CASES: list[dict[str, Any]] = [
    {"reference": ["Paris"]},
    {"reference": ["Rome"]},
    {"reference": []},
    {"reference": [None]},
    {},
]
OUTPUTS = ["paris.", "Milan", "a", "None", "c"]
SETTINGS = {"expected": "{reference[0]}"}
SCORES = """
    SELECT o.text, s.value FROM scores s JOIN outputs o ON o.id = s.output_id
    ORDER BY s.scorer_id, o.id
"""


@pytest.fixture
async def run_id(engine: AsyncEngine) -> int:
    """A finished run with one output per case."""
    async with AsyncSession(engine) as session, session.begin():
        version = await import_dataset(session, "d", CASES)
        target = insert(Target).values(
            name="t", model="m", prompt_template="", params={}
        )
        target_id = (await session.execute(target.returning(Target.id))).scalar_one()
        run = insert(Run).values(
            dataset_version_id=version.version_id, target_id=target_id
        )
        run_id = (await session.execute(run.returning(Run.id))).scalar_one()
        case_ids = await session.scalars(
            select(models.TestCase.id).order_by(models.TestCase.position)
        )
        await session.execute(
            insert(Output),
            [
                {"run_id": run_id, "test_case_id": case, "text": text, "latency_ms": 1}
                for case, text in zip(case_ids, OUTPUTS, strict=True)
            ],
        )
    return run_id


async def test_scores_are_saved_and_cases_without_an_answer_skipped(
    engine: AsyncEngine, run_id: int
) -> None:
    summary = await score_run(engine, run_id, "normalised_match", SETTINGS)

    assert (summary.scored, summary.skipped) == (2, 3)
    assert await run_query(engine, SCORES) == [("paris.", 1.0), ("Milan", 0.0)]


async def test_scoring_again_changes_nothing(engine: AsyncEngine, run_id: int) -> None:
    first = await score_run(engine, run_id, "exact_match", SETTINGS)
    second = await score_run(engine, run_id, "exact_match", SETTINGS)

    assert first == second
    assert len(await run_query(engine, SCORES)) == 2


async def test_new_settings_or_version_keep_old_scores(
    engine: AsyncEngine, run_id: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    await score_run(engine, run_id, "regex", {"pattern": "a"})
    await score_run(engine, run_id, "regex", {"pattern": "z"})
    newer = scorers.RegisteredScorer("regex", 2, scorers.regex)
    monkeypatch.setitem(scorers.SCORERS, "regex", newer)
    await score_run(engine, run_id, "regex", {"pattern": "a"})

    assert await run_query(
        engine,
        "SELECT config->>'pattern', left(version, 2), count(*), sum(value) FROM scores"
        " JOIN scorers ON scorers.id = scorer_id GROUP BY scorers.id ORDER BY 2, 1",
    ) == [("a", "1-", 5, 3.0), ("z", "1-", 5, 0.0), ("a", "2-", 5, 3.0)]


async def test_a_new_scorer_needs_only_one_function(
    engine: AsyncEngine, run_id: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(scorers, "SCORERS", dict(scorers.SCORERS))

    @scorer("max_length")
    def max_length(output: str, *, limit: int) -> ScoreResult:
        return ScoreResult(float(len(output) <= limit), {"length": len(output)})

    summary = await score_run(engine, run_id, "max_length", {"limit": 5})

    assert summary.scored == 5
    assert [row[1] for row in await run_query(engine, SCORES)] == [0, 1, 1, 1, 1]


@pytest.mark.parametrize(
    ("name", "settings", "message"),
    [
        ("exact_match", {}, "missing a required.*expected"),
        ("regex", {"pattern": "a", "typo": 1}, "unexpected.*typo"),
        ("exact_match", {"expected": "{wrong_field}"}, "every case was skipped"),
        ("exact_match", {"expected": "{oops"}, "can't use template"),
        ("regex", {"pattern": "("}, "invalid pattern"),
    ],
)
async def test_mistakes_are_reported_and_save_nothing(
    engine: AsyncEngine, run_id: int, name: str, settings: dict[str, Any], message: str
) -> None:
    with pytest.raises(ScoringError, match=message):
        await score_run(engine, run_id, name, settings)

    assert await run_query(engine, "SELECT count(*) FROM scorers") == [(0,)]


async def test_run_without_outputs(engine: AsyncEngine) -> None:
    with pytest.raises(ScoringError, match="has no outputs"):
        await score_run(engine, 999, "exact_match", SETTINGS)
