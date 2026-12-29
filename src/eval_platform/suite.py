"""A suite file says what to run and what counts as good enough."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from eval_platform.datasets import import_dataset, read_jsonl
from eval_platform.gate import GateConfig
from eval_platform.llm import GenerateParams, LLMClient
from eval_platform.models import Run, Target
from eval_platform.runner import RunnerConfig, RunSummary, execute_run
from eval_platform.scoring import score_run


class SuiteError(Exception):
    """The suite file is wrong, or the run didn't finish."""


class Suite(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    dataset: str  # a JSONL file, relative to the suite file
    model: str
    prompt: str
    max_tokens: int = Field(default=512, ge=1)
    scorer: str
    settings: dict[str, Any] = {}
    gate: GateConfig


def load_suite(path: Path) -> Suite:
    try:
        return Suite.model_validate(yaml.safe_load(path.read_bytes()))
    except (yaml.YAMLError, ValidationError) as error:
        raise SuiteError(f"{path}: {error}") from error


async def _find_or_create_run(
    engine: AsyncEngine, suite: Suite, dataset: str, rows: list[dict[str, Any]]
) -> int:
    params = asdict(GenerateParams(max_tokens=suite.max_tokens))
    settings = json.dumps([suite.model, suite.prompt, params], sort_keys=True)
    name = f"{suite.model}-{hashlib.sha256(settings.encode()).hexdigest()[:12]}"
    async with AsyncSession(engine) as session, session.begin():
        version = await import_dataset(session, dataset, rows)
        await session.execute(
            insert(Target)
            .values(
                name=name,
                model=suite.model,
                prompt_template=suite.prompt,
                params=params,
            )
            .on_conflict_do_nothing()
        )
        target_id = (
            await session.execute(select(Target.id).where(Target.name == name))
        ).scalar_one()
        same = {"dataset_version_id": version.version_id, "target_id": target_id}
        unfinished = await session.scalar(
            select(Run.id)
            .filter_by(**same)
            .where(Run.status != "completed")
            .order_by(Run.id.desc())
            .limit(1)
        )
        if unfinished is not None:
            return unfinished
        return (
            await session.execute(insert(Run).values(**same).returning(Run.id))
        ).scalar_one()


async def run_suite(
    engine: AsyncEngine, path: Path, client: LLMClient, config: RunnerConfig
) -> tuple[int, RunSummary]:
    """Answer and score every case. Carries on with the last run if it's unfinished."""
    suite = load_suite(path)
    file = path.parent / suite.dataset
    if not file.is_file():
        raise SuiteError(f"{path}: there is no dataset at {file}")
    run_id = await _find_or_create_run(engine, suite, file.stem, read_jsonl(file))
    summary = await execute_run(engine, run_id, client, config)
    if summary.failures:
        reason = next(iter(summary.failures.values()))
        raise SuiteError(
            f"run {run_id}: {len(summary.failures)} cases failed, e.g. {reason}. "
            "Run it again to retry them."
        )
    await score_run(engine, run_id, suite.scorer, suite.settings)
    return run_id, summary
