import asyncio
import sys
import time
from collections import Counter
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from sqlalchemy import insert, select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine

from eval_platform.datasets import import_dataset
from eval_platform.fake_llm import FakeLLM
from eval_platform.llm import GenerateParams, LLMError, Response
from eval_platform.models import Run, Target
from eval_platform.runner import (
    RunError,
    RunnerConfig,
    backoff_seconds,
    execute_run,
)

pytestmark = pytest.mark.anyio

FAST = RunnerConfig(
    concurrency=50,
    calls_per_second=100_000,
    burst=1000,
    max_attempts=10,
    backoff_base_seconds=0.001,
)


@pytest.fixture
async def engine(db: str) -> AsyncIterator[AsyncEngine]:
    engine = create_async_engine(db)
    yield engine
    await engine.dispose()


async def create_run(
    engine: AsyncEngine, cases: int, template: str = "Q: {question}"
) -> int:
    """Create a run, reusing the dataset version and target if they exist."""
    rows = [{"question": f"question {number}"} for number in range(cases)]
    async with AsyncSession(engine) as session, session.begin():
        version = await import_dataset(session, "d", rows)
        find_target = select(Target.id).where(Target.name == template)
        target_id = (await session.execute(find_target)).scalar_one_or_none()
        if target_id is None:
            new_target = insert(Target).values(
                name=template, model="fake", prompt_template=template, params={}
            )
            target_id = (
                await session.execute(new_target.returning(Target.id))
            ).scalar_one()
        new_run = insert(Run).values(
            dataset_version_id=version.version_id, target_id=target_id
        )
        return (await session.execute(new_run.returning(Run.id))).scalar_one()


async def query(engine: AsyncEngine, sql: str) -> list[tuple[object, ...]]:
    async with engine.connect() as conn:
        return [tuple(row) for row in await conn.execute(text(sql))]


class RecordingLLM:
    """Fails each prompt's first `failures` calls and records what happens."""

    model = "fake"

    def __init__(
        self, failures: int = 0, retryable: bool = True, delay: float = 0.001
    ) -> None:
        self.failures = failures
        self.retryable = retryable
        self.delay = delay
        self.calls: Counter[str] = Counter()
        self.active = 0
        self.most_active = 0

    async def generate(self, prompt: str, params: GenerateParams) -> Response:
        self.calls[prompt] += 1
        self.active += 1
        self.most_active = max(self.most_active, self.active)
        await asyncio.sleep(self.delay)
        self.active -= 1
        if self.calls[prompt] <= self.failures:
            raise LLMError("simulated failure", retryable=self.retryable)
        return Response("ok", 1, 1, 1, "stop")


CRASHING_RUN = """
import asyncio, sys
from sqlalchemy.ext.asyncio import create_async_engine
from eval_platform.db import database_url
from eval_platform.fake_llm import FakeLLM
from eval_platform.runner import execute_run
from test_runner import FAST

engine = create_async_engine(database_url())
asyncio.run(execute_run(engine, int(sys.argv[1]), FakeLLM(error_rate=0.1), FAST))
"""


async def test_killed_run_resumes_without_losing_or_repeating_outputs(
    engine: AsyncEngine,
) -> None:
    cases = 10_000
    run_id = await create_run(engine, cases)
    count = f"SELECT count(*) FROM outputs WHERE run_id = {run_id}"

    # db sets DATABASE_URL, which the new process inherits.
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-c", CRASHING_RUN, str(run_id), cwd=Path(__file__).parent
    )
    try:
        deadline = time.monotonic() + 60
        saved = 0
        while saved < cases / 2:
            assert process.returncode is None, "finished or crashed before the kill"
            assert time.monotonic() < deadline
            await asyncio.sleep(0.05)
            [(saved,)] = await query(engine, count)  # type: ignore[assignment]
    finally:
        if process.returncode is None:
            process.kill()  # SIGKILL: no chance to clean up
        await process.wait()

    summary = await execute_run(engine, run_id, FakeLLM(error_rate=0.1), FAST)

    assert cases / 2 <= summary.skipped < cases
    assert summary.skipped + summary.saved == cases
    assert await query(
        engine,
        "SELECT count(*), count(DISTINCT test_case_id),"
        " (SELECT status FROM runs) FROM outputs",
    ) == [(cases, cases, "completed")]

    # An identical second run needs no LLM calls at all.
    client = RecordingLLM()
    second_run_id = await create_run(engine, cases)
    second = await execute_run(engine, second_run_id, client, FAST)

    assert (second.saved, second.cache_hits) == (cases, cases)
    assert not client.calls
    assert await query(
        engine,
        f"SELECT count(*) FROM outputs WHERE run_id = {second_run_id} AND cache_hit",
    ) == [(cases,)]
    assert await query(
        engine,
        "SELECT count(*) FROM outputs a JOIN outputs b USING (test_case_id)"
        " WHERE a.run_id < b.run_id AND a.text <> b.text",
    ) == [(0,)]


async def test_two_runners_on_one_run_save_no_duplicates(engine: AsyncEngine) -> None:
    run_id = await create_run(engine, 200)

    await asyncio.gather(
        *(execute_run(engine, run_id, RecordingLLM(), FAST) for _ in range(2))
    )

    assert await query(engine, "SELECT count(*) FROM outputs") == [(200,)]


async def test_prompt_is_filled_in_and_concurrency_is_capped(
    engine: AsyncEngine,
) -> None:
    # Calls must last much longer than the database work, or they may never overlap.
    client = RecordingLLM(delay=0.05)
    config = RunnerConfig(concurrency=5, calls_per_second=100_000, burst=1000)

    await execute_run(engine, await create_run(engine, 50), client, config)

    assert client.calls == {f"Q: question {number}": 1 for number in range(50)}
    assert client.most_active == 5


async def test_retryable_error_is_retried(engine: AsyncEngine) -> None:
    client = RecordingLLM(failures=2)

    summary = await execute_run(engine, await create_run(engine, 5), client, FAST)

    assert summary.saved == 5
    assert set(client.calls.values()) == {3}


@pytest.mark.parametrize(("retryable", "calls"), [(True, 10), (False, 1)])
async def test_failed_cases_are_tried_again_on_resume(
    engine: AsyncEngine, retryable: bool, calls: int
) -> None:
    run_id = await create_run(engine, 3)
    client = RecordingLLM(failures=calls, retryable=retryable)

    failed = await execute_run(engine, run_id, client, FAST)

    assert len(failed.failures) == 3
    assert set(client.calls.values()) == {calls}
    assert await query(engine, "SELECT status FROM runs") == [("failed",)]

    resumed = await execute_run(engine, run_id, client, FAST)

    assert resumed.saved == 3
    assert await query(engine, "SELECT status FROM runs") == [("completed",)]


async def test_rate_limit_includes_retries(engine: AsyncEngine) -> None:
    config = RunnerConfig(calls_per_second=100, burst=1, backoff_base_seconds=0.001)
    run_id = await create_run(engine, 10)

    start = time.monotonic()
    await execute_run(engine, run_id, RecordingLLM(failures=1), config)

    # 10 cases x 2 attempts = 20 calls: the first is free, then one every 10 ms.
    assert time.monotonic() - start >= 0.19


async def test_bad_template_fails_before_any_call(engine: AsyncEngine) -> None:
    client = RecordingLLM()
    run_id = await create_run(engine, 3, template="{missing}")

    with pytest.raises(RunError, match="missing"):
        await execute_run(engine, run_id, client, FAST)

    assert not client.calls
    assert await query(engine, "SELECT status FROM runs") == [("pending",)]


def test_backoff_doubles_up_to_the_cap() -> None:
    config = RunnerConfig(backoff_base_seconds=1, backoff_cap_seconds=5)
    for attempt, longest in enumerate([1, 2, 4, 5, 5]):
        waits = [backoff_seconds(attempt, config) for _ in range(200)]
        assert longest / 2 <= min(waits) < max(waits) <= longest
