import hashlib
import inspect
import json
import string
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from eval_platform.models import Output, Score, Scorer, TestCase
from eval_platform.scorers import ScoringError, SkipCaseError, get_scorer


@dataclass(frozen=True)
class ScoreSummary:
    scorer_id: int
    scored: int
    skipped: int  # cases without a usable expected answer


class _ExpectedFormatter(string.Formatter):
    """Like str.format, but a null field counts as missing instead of 'None'."""

    def get_field(
        self, field_name: str, args: Sequence[Any], kwargs: Mapping[str, Any]
    ) -> Any:
        value, key = super().get_field(field_name, args, kwargs)
        if value is None:
            raise LookupError(field_name)
        return value, key


def _fill_in(settings: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    """Fill in `expected`, e.g. "{reference[0]}", from the test case."""
    if "expected" not in settings:
        return settings
    template = settings["expected"]
    try:
        expected = _ExpectedFormatter().vformat(template, (), case)
    except LookupError as error:
        raise SkipCaseError(f"nothing in this case for {template}") from error
    except (ValueError, TypeError, AttributeError) as error:
        raise ScoringError(f"can't use template {template!r}: {error}") from error
    return {**settings, "expected": expected}


async def save_scorer(
    conn: AsyncConnection, name: str, version: str, settings: dict[str, Any]
) -> int:
    """Find or create the row for this exact scorer, version and settings."""
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    full_version = f"{version}-{digest[:12]}"
    await conn.execute(
        insert(Scorer)
        .values(name=name, version=full_version, config=settings)
        .on_conflict_do_nothing()
    )
    return (
        await conn.execute(
            select(Scorer.id).where(Scorer.name == name, Scorer.version == full_version)
        )
    ).scalar_one()


async def score_run(
    engine: AsyncEngine, run_id: int, scorer_name: str, settings: dict[str, Any]
) -> ScoreSummary:
    """Score every output in a run and save the results, all or nothing.

    Scoring again with the same scorer and settings changes nothing.
    """
    scorer = get_scorer(scorer_name)
    try:
        inspect.signature(scorer.score).bind("", **settings)
    except TypeError as error:
        raise ScoringError(f"wrong settings for '{scorer_name}': {error}") from error

    async with engine.begin() as conn:
        outputs = (
            await conn.execute(
                select(Output.id, Output.text, TestCase.data)
                .join(TestCase, Output.test_case_id == TestCase.id)
                .where(Output.run_id == run_id)
            )
        ).all()
        if not outputs:
            raise ScoringError(f"run {run_id} has no outputs")

        scores = []
        for output in outputs:
            try:
                result = scorer.score(output.text, **_fill_in(settings, output.data))
            except SkipCaseError:
                continue
            scores.append(
                {
                    "output_id": output.id,
                    "value": result.value,
                    "details": result.details,
                }
            )
        if not scores:
            raise ScoringError(
                "every case was skipped; check that the expected answer is right"
            )

        scorer_id = await save_scorer(conn, scorer.name, str(scorer.version), settings)
        await conn.execute(
            insert(Score).on_conflict_do_nothing(),
            [{"scorer_id": scorer_id, **score} for score in scores],
        )
    return ScoreSummary(scorer_id, len(scores), len(outputs) - len(scores))
