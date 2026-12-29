import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import httpx2
import typer
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine

from eval_platform.comparison import ComparisonError, compare_runs, load_answers
from eval_platform.datasets import (
    DatasetError,
    ImportResult,
    import_dataset,
    read_jsonl,
)
from eval_platform.db import database_url
from eval_platform.gate import check_gate
from eval_platform.llm import LLMClient
from eval_platform.ollama import OllamaClient
from eval_platform.report import MAX_REGRESSIONS, to_markdown
from eval_platform.runner import RunError, RunnerConfig, RunSummary
from eval_platform.scorers import ScoringError
from eval_platform.scoring import score_run
from eval_platform.suite import SuiteError, load_suite, run_suite

OLLAMA_URL = "http://localhost:11434"
# Mistakes in the input. Exit code 2 tells them apart from 1, a failed gate.
EXPECTED_ERRORS = (ComparisonError, DatasetError, RunError, ScoringError, SuiteError)

app = typer.Typer(no_args_is_help=True)
dataset_app = typer.Typer(no_args_is_help=True, help="Manage datasets.")
app.add_typer(dataset_app, name="dataset")


async def _import(name: str, rows: list[dict[str, Any]]) -> ImportResult:
    engine = create_async_engine(database_url())
    try:
        async with AsyncSession(engine) as session, session.begin():
            return await import_dataset(session, name, rows)
    finally:
        await engine.dispose()


@dataset_app.command("import")
def import_command(
    file: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    name: Annotated[
        str | None, typer.Option(help="Dataset name. Defaults to the file name.")
    ] = None,
) -> None:
    """Import a JSONL file as a dataset version."""
    name = name or file.stem
    try:
        rows = read_jsonl(file)
    except DatasetError as error:
        typer.echo(f"Can't import {file}: {error}", err=True)
        raise typer.Exit(1) from error
    result = asyncio.run(_import(name, rows))
    action = "Created" if result.created else "Already imported as"
    typer.echo(
        f"{action} version {result.version_id} of '{name}': "
        f"{result.case_count} cases, hash {result.content_hash[:12]}"
    )


@asynccontextmanager
async def _engine() -> AsyncIterator[AsyncEngine]:
    engine = create_async_engine(database_url())
    try:
        yield engine
    finally:
        await engine.dispose()


@asynccontextmanager
async def model_client(model: str) -> AsyncIterator[LLMClient]:
    async with httpx2.AsyncClient(base_url=OLLAMA_URL) as http:
        yield OllamaClient(http, model)


SuiteFile = Annotated[Path, typer.Argument(exists=True, dir_okay=False)]


async def _run(file: Path) -> tuple[int, RunSummary]:
    # A local model answers only a few prompts at once, however many are sent.
    config = RunnerConfig(concurrency=2)
    async with _engine() as engine, model_client(load_suite(file).model) as client:
        return await run_suite(engine, file, client, config)


@app.command("run")
def run_command(suite: SuiteFile) -> None:
    """Run a suite and print the run's id. Run it again to finish an interrupted run."""
    try:
        run_id, summary = asyncio.run(_run(suite))
    except EXPECTED_ERRORS as error:
        typer.echo(f"Can't run {suite}: {error}", err=True)
        raise typer.Exit(2) from error
    typer.echo(
        f"{summary.saved} cases answered ({summary.cache_hits} from the cache), "
        f"{summary.skipped} already done",
        err=True,
    )
    typer.echo(run_id)  # alone on stdout, so a script can capture it


async def _compare(baseline: int, candidate: int, file: Path) -> tuple[str, bool]:
    suite = load_suite(file)
    async with _engine() as engine:
        # Score both runs the same way, even if they were scored differently before.
        await score_run(engine, baseline, suite.scorer, suite.settings)
        scored = await score_run(engine, candidate, suite.scorer, suite.settings)
        comparison = await compare_runs(engine, baseline, candidate, scored.scorer_id)
        worst = [case.case_number for case in comparison.regressions[:MAX_REGRESSIONS]]
        answers = await load_answers(engine, baseline, candidate, worst)
    gate = check_gate(comparison, suite.gate)
    return to_markdown(comparison, gate, answers), gate.passed


@app.command("compare")
def compare_command(
    baseline: Annotated[int, typer.Argument(min=1, help="Run to compare with.")],
    candidate: Annotated[int, typer.Argument(min=1, help="Run to check.")],
    suite: Annotated[
        Path,
        typer.Option(
            exists=True, dir_okay=False, help="Suite whose scorer and gate to use."
        ),
    ],
) -> None:
    """Compare two runs. Exits with 1 if the gate fails."""
    try:
        report, passed = asyncio.run(_compare(baseline, candidate, suite))
    except EXPECTED_ERRORS as error:
        typer.echo(f"Can't compare: {error}", err=True)
        raise typer.Exit(2) from error
    typer.echo(report)
    if not passed:
        raise typer.Exit(1)
