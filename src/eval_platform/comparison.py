"""Compare two runs of the same cases."""

import asyncio
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean
from typing import Any

from sqlalchemy import Subquery, select
from sqlalchemy.ext.asyncio import AsyncEngine
from sqlalchemy.orm import aliased

from eval_platform.bootstrap import bootstrap_interval
from eval_platform.models import Output, Run, Score, TestCase


class ComparisonError(Exception):
    """The two runs can't be compared."""


@dataclass(frozen=True)
class CaseScores:
    case_number: int  # its row in the dataset, counting from 1
    tags: frozenset[str]
    before: float | None  # None if this run has no score for the case
    after: float | None


@dataclass(frozen=True)
class CaseChange:
    case_number: int
    tags: frozenset[str]
    before: float
    after: float

    @property
    def change(self) -> float:
        return self.after - self.before


@dataclass(frozen=True)
class MeanChange:
    """The average change in score, with its 95% interval. Below 0 is worse."""

    cases: int
    mean: float
    low: float
    high: float


@dataclass(frozen=True)
class Comparison:
    overall: MeanChange
    by_tag: dict[str, MeanChange]
    regressions: list[CaseChange]  # biggest drop first
    only_before: list[int]  # cases with a score in just one of the runs
    only_after: list[int]
    unscored: int  # cases with no score in either run


def _mean_change(cases: Sequence[CaseChange]) -> MeanChange:
    changes = [case.change for case in cases]
    # Each case is compared with itself, so differences in difficulty cancel out.
    low, high = bootstrap_interval(changes, fmean)
    return MeanChange(len(changes), fmean(changes), low, high)


def compare_scores(cases: Sequence[CaseScores]) -> Comparison:
    matched = []
    only_before, only_after = [], []
    for case in cases:
        if case.before is not None and case.after is not None:
            matched.append(
                CaseChange(case.case_number, case.tags, case.before, case.after)
            )
        elif case.before is not None:
            only_before.append(case.case_number)
        elif case.after is not None:
            only_after.append(case.case_number)
    if not matched:
        raise ComparisonError(
            "no case has a score in both runs; score both with this scorer first"
        )

    tagged = defaultdict(list)
    for change in matched:
        for tag in change.tags:
            tagged[tag].append(change)
    return Comparison(
        overall=_mean_change(matched),
        by_tag={tag: _mean_change(tagged[tag]) for tag in sorted(tagged)},
        regressions=sorted(
            (case for case in matched if case.change < 0),
            key=lambda case: (case.change, case.case_number),
        ),
        only_before=only_before,
        only_after=only_after,
        unscored=len(cases) - len(matched) - len(only_before) - len(only_after),
    )


def _tags(case_number: int, data: dict[str, Any]) -> frozenset[str]:
    """A case's "tags" list, plus its "category" as MT-Bench has it."""
    tags = data.get("tags") or []
    if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
        raise ComparisonError(f'case {case_number}: "tags" must be a list of strings')
    category = data.get("category")
    return frozenset(tags + ([category] if isinstance(category, str) else []))


def _scores(run_id: int, scorer_id: int) -> Subquery:
    return (
        select(Output.test_case_id, Score.value)
        .join(Score, Score.output_id == Output.id)
        .where(Output.run_id == run_id, Score.scorer_id == scorer_id)
        .subquery()
    )


async def compare_runs(
    engine: AsyncEngine, baseline_id: int, candidate_id: int, scorer_id: int
) -> Comparison:
    """Compare a run with a baseline, case by case, using one scorer's scores."""
    before, after = _scores(baseline_id, scorer_id), _scores(candidate_id, scorer_id)
    async with engine.connect() as conn:
        runs = await conn.execute(
            select(Run.id, Run.dataset_version_id).where(
                Run.id.in_([baseline_id, candidate_id])
            )
        )
        versions = {run.id: run.dataset_version_id for run in runs}
        for run_id in (baseline_id, candidate_id):
            if run_id not in versions:
                raise ComparisonError(f"run {run_id} doesn't exist")
        if versions[baseline_id] != versions[candidate_id]:
            raise ComparisonError("the runs used different dataset versions")
        rows = await conn.execute(
            select(
                TestCase.position,
                TestCase.data,
                before.c.value.label("before"),
                after.c.value.label("after"),
            )
            .outerjoin(before, before.c.test_case_id == TestCase.id)
            .outerjoin(after, after.c.test_case_id == TestCase.id)
            .where(TestCase.dataset_version_id == versions[baseline_id])
            .order_by(TestCase.position)
        )
        cases = [
            CaseScores(
                row.position + 1,
                _tags(row.position + 1, row.data),
                row.before,
                row.after,
            )
            for row in rows
        ]
    # Resampling is pure computation, so keep it off the event loop.
    return await asyncio.to_thread(compare_scores, cases)


@dataclass(frozen=True)
class CaseAnswers:
    data: dict[str, Any]
    before: str
    after: str


async def load_answers(
    engine: AsyncEngine, baseline_id: int, candidate_id: int, case_numbers: list[int]
) -> dict[int, CaseAnswers]:
    """What both runs answered for the given cases, by case number."""
    before, after = aliased(Output), aliased(Output)
    async with engine.connect() as conn:
        rows = await conn.execute(
            select(
                TestCase.position,
                TestCase.data,
                before.text.label("before"),
                after.text.label("after"),
            )
            .join(before, before.test_case_id == TestCase.id)
            .join(after, after.test_case_id == TestCase.id)
            .where(
                before.run_id == baseline_id,
                after.run_id == candidate_id,
                TestCase.position.in_([number - 1 for number in case_numbers]),
            )
        )
        return {
            row.position + 1: CaseAnswers(row.data, row.before, row.after)
            for row in rows
        }
