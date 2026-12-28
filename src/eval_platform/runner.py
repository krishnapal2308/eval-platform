import asyncio
import hashlib
import json
import logging
import random
from dataclasses import asdict, dataclass, field
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from eval_platform.llm import GenerateParams, LLMClient, LLMError, Response
from eval_platform.models import LLMCache, Output, Run, Target, TestCase
from eval_platform.rate_limit import TokenBucket

logger = logging.getLogger(__name__)


class RunError(Exception):
    """The run can't start."""


@dataclass(frozen=True)
class RunnerConfig:
    concurrency: int = 10
    calls_per_second: float = 50
    burst: int = 10
    max_attempts: int = 5
    backoff_base_seconds: float = 0.5
    backoff_cap_seconds: float = 30


@dataclass
class RunSummary:
    """What this execution did. Outputs saved by earlier ones count as skipped."""

    skipped: int = 0
    saved: int = 0
    cache_hits: int = 0
    failures: dict[int, str] = field(default_factory=dict)  # test case id -> error


def cache_key(model: str, prompt: str, params: GenerateParams) -> str:
    call = json.dumps([model, prompt, asdict(params)], sort_keys=True)
    return hashlib.sha256(call.encode()).hexdigest()


def backoff_seconds(attempt: int, config: RunnerConfig) -> float:
    """How long to wait after failed attempt number `attempt`, counting from 0."""
    wait = min(config.backoff_cap_seconds, config.backoff_base_seconds * 2**attempt)
    return wait * random.uniform(0.5, 1)


def render_prompt(template: str, data: dict[str, Any]) -> str:
    """Fill in a template such as "Answer this: {turns[0]}" from a test case."""
    try:
        return template.format_map(data)
    except (LookupError, ValueError, TypeError, AttributeError) as error:
        raise RunError(f"can't fill in the prompt template: {error!r}") from error


async def execute_run(
    engine: AsyncEngine, run_id: int, client: LLMClient, config: RunnerConfig
) -> RunSummary:
    """Answer every test case in the run that has no output yet.

    Safe to call again after a crash or failures: it carries on with what's missing.
    """
    async with engine.begin() as conn:
        target = (
            await conn.execute(
                select(Target.model, Target.prompt_template, Target.params)
                .join(Run, Run.target_id == Target.id)
                .where(Run.id == run_id)
            )
        ).one_or_none()
        if target is None:
            raise RunError(f"run {run_id} doesn't exist")
        if target.model != client.model:
            raise RunError(f"run needs {target.model}, client has {client.model}")
        params = GenerateParams(**target.params)

        done = select(Output.test_case_id).where(Output.run_id == run_id)
        skipped = (
            await conn.execute(select(func.count()).select_from(done.subquery()))
        ).scalar_one()
        cases = await conn.execute(
            select(TestCase.id, TestCase.data)
            .join(Run, Run.dataset_version_id == TestCase.dataset_version_id)
            .where(Run.id == run_id, TestCase.id.not_in(done))
            .order_by(TestCase.position)
        )
        # Fill in every prompt first, so a bad template fails before any LLM call.
        prompts = {
            case.id: render_prompt(target.prompt_template, case.data) for case in cases
        }
        await conn.execute(
            update(Run)
            .where(Run.id == run_id)
            .values(status="running", finished_at=None)
        )

    summary = RunSummary(skipped=skipped)
    slots = asyncio.Semaphore(config.concurrency)
    bucket = TokenBucket(config.calls_per_second, config.burst)

    async def answer(case_id: int, prompt: str) -> None:
        async with slots:
            key = cache_key(client.model, prompt, params)
            response = await read_cache(engine, key)
            cache_hit = response is not None
            if response is None:
                try:
                    response = await generate_with_retries(
                        client, prompt, params, bucket, config
                    )
                except LLMError as error:
                    logger.warning("test case %s failed: %s", case_id, error)
                    summary.failures[case_id] = str(error)
                    return
            await _save(engine, run_id, case_id, key, response, cache_hit)
            summary.saved += 1
            summary.cache_hits += cache_hit

    async with asyncio.TaskGroup() as tasks:
        for case_id, prompt in prompts.items():
            tasks.create_task(answer(case_id, prompt))

    async with engine.begin() as conn:
        await conn.execute(
            update(Run)
            .where(Run.id == run_id)
            .values(
                status="failed" if summary.failures else "completed",
                finished_at=func.now(),
            )
        )
    return summary


async def generate_with_retries(
    client: LLMClient,
    prompt: str,
    params: GenerateParams,
    bucket: TokenBucket,
    config: RunnerConfig,
) -> Response:
    """Call the model, retrying errors that might go away."""
    attempt = 0
    while True:
        await bucket.take()
        try:
            return await client.generate(prompt, params)
        except LLMError as error:
            if not error.retryable or attempt + 1 >= config.max_attempts:
                raise
        await asyncio.sleep(backoff_seconds(attempt, config))
        attempt += 1


async def read_cache(engine: AsyncEngine, key: str) -> Response | None:
    async with engine.connect() as conn:
        saved = (
            await conn.execute(select(LLMCache.response).where(LLMCache.key == key))
        ).scalar_one_or_none()
    return None if saved is None else Response(**saved)


async def write_cache(conn: AsyncConnection, key: str, response: Response) -> None:
    await conn.execute(
        insert(LLMCache)
        .values(key=key, response=asdict(response))
        .on_conflict_do_nothing()
    )


async def _save(
    engine: AsyncEngine,
    run_id: int,
    case_id: int,
    key: str,
    response: Response,
    cache_hit: bool,
) -> None:
    """Save the output and its cache entry together, or neither."""
    async with engine.begin() as conn:
        if not cache_hit:
            await write_cache(conn, key, response)
        await conn.execute(
            insert(Output)
            .values(
                run_id=run_id,
                test_case_id=case_id,
                text=response.text,
                latency_ms=response.latency_ms,
                cache_hit=cache_hit,
            )
            .on_conflict_do_nothing()
        )
