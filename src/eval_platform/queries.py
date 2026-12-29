"""Lists shared by the API and the pages."""

from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncEngine

from eval_platform.models import (
    Dataset,
    DatasetVersion,
    Output,
    Run,
    Score,
    Scorer,
    Target,
    TestCase,
)


@dataclass(frozen=True)
class DatasetVersionInfo:
    dataset: str
    version_id: int
    content_hash: str
    cases: int
    created_at: datetime


@dataclass(frozen=True)
class RunScore:
    scorer_id: int
    scorer: str
    scored: int
    mean: float


@dataclass(frozen=True)
class RunInfo:
    id: int
    dataset: str
    dataset_version_id: int
    target: str
    model: str
    status: str
    outputs: int
    created_at: datetime
    scores: list[RunScore]


async def list_datasets(engine: AsyncEngine) -> list[DatasetVersionInfo]:
    async with engine.connect() as conn:
        rows = await conn.execute(
            select(
                Dataset.name,
                DatasetVersion.id,
                DatasetVersion.content_hash,
                func.count(TestCase.id).label("cases"),
                DatasetVersion.created_at,
            )
            .join(DatasetVersion, DatasetVersion.dataset_id == Dataset.id)
            .outerjoin(TestCase, TestCase.dataset_version_id == DatasetVersion.id)
            .group_by(Dataset.id, DatasetVersion.id)
            .order_by(Dataset.name, DatasetVersion.id.desc())
        )
        return [DatasetVersionInfo(*row) for row in rows]


async def list_runs(
    engine: AsyncEngine, limit: int, before: int | None = None
) -> list[RunInfo]:
    """The newest runs. For the next page, pass the last id you got as `before`."""
    page = select(Run).order_by(Run.id.desc()).limit(limit)
    if before is not None:
        page = page.where(Run.id < before)
    run = page.subquery()
    async with engine.connect() as conn:
        rows = (
            await conn.execute(
                select(
                    run.c.id,
                    Dataset.name.label("dataset"),
                    run.c.dataset_version_id,
                    Target.name.label("target"),
                    Target.model,
                    run.c.status,
                    select(func.count())
                    .where(Output.run_id == run.c.id)
                    .scalar_subquery()
                    .label("outputs"),
                    run.c.created_at,
                )
                .join(Target, Target.id == run.c.target_id)
                .join(DatasetVersion, DatasetVersion.id == run.c.dataset_version_id)
                .join(Dataset, Dataset.id == DatasetVersion.dataset_id)
                .order_by(run.c.id.desc())
            )
        ).all()
        scores: dict[int, list[RunScore]] = {row.id: [] for row in rows}
        means = await conn.execute(
            select(
                Output.run_id,
                Scorer.id,
                Scorer.name,
                func.count().label("scored"),
                func.avg(Score.value).label("mean"),
            )
            .join(Score, Score.output_id == Output.id)
            .join(Scorer, Scorer.id == Score.scorer_id)
            .where(Output.run_id.in_(scores))
            .group_by(Output.run_id, Scorer.id)
            .order_by(Scorer.id)
        )
        for row in means:
            scores[row.run_id].append(RunScore(row.id, row.name, row.scored, row.mean))
    return [RunInfo(*row, scores=scores[row.id]) for row in rows]
