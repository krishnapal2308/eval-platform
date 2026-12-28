import asyncio
import time

import pytest

from eval_platform.fake_llm import FakeLLM
from eval_platform.llm import GenerateParams, LLMError

pytestmark = pytest.mark.anyio

PROMPTS = [f"prompt {number}" for number in range(1000)]


async def outcomes(client: FakeLLM, prompts: list[str]) -> dict[str, str]:
    """Call the client for every prompt at once; failures are recorded as 'error'."""

    async def one(prompt: str) -> str:
        try:
            return (await client.generate(prompt, GenerateParams())).text
        except LLMError:
            return "error"

    replies = await asyncio.gather(*(one(prompt) for prompt in prompts))
    return dict(zip(prompts, replies, strict=True))


async def test_results_do_not_depend_on_call_order() -> None:
    forwards = await outcomes(FakeLLM(error_rate=0.3), PROMPTS)
    backwards = await outcomes(FakeLLM(error_rate=0.3), PROMPTS[::-1])

    assert forwards == backwards


async def test_seed_changes_replies() -> None:
    first = await outcomes(FakeLLM(seed=1), PROMPTS)
    second = await outcomes(FakeLLM(seed=2), PROMPTS)

    assert first != second


@pytest.mark.parametrize("error_rate", [0, 0.3, 1])
async def test_error_rate(error_rate: float) -> None:
    replies = await outcomes(FakeLLM(error_rate=error_rate), PROMPTS)

    failed = list(replies.values()).count("error") / len(PROMPTS)
    assert failed == pytest.approx(error_rate, abs=0.05)


async def test_failed_call_can_succeed_on_retry() -> None:
    client = FakeLLM(error_rate=0.5)
    first = await outcomes(client, PROMPTS)
    failed = [prompt for prompt, reply in first.items() if reply == "error"]

    retried = await outcomes(client, failed)

    succeeded = [reply for reply in retried.values() if reply != "error"]
    assert 0 < len(succeeded) < len(failed)


async def test_delay_does_not_block_other_calls() -> None:
    start = time.perf_counter()
    await outcomes(FakeLLM(delay_seconds=0.1), PROMPTS[:50])

    # One after another, 50 calls would take 5 seconds.
    assert 0.1 <= time.perf_counter() - start < 1
