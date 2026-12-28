"""How OllamaClient builds requests and reports failures, without a real server."""

import asyncio
import json
from collections.abc import Callable, Coroutine
from typing import Any

import httpx2
import pytest

from eval_platform.llm import GenerateParams, LLMError, Response
from eval_platform.ollama import OllamaClient

pytestmark = pytest.mark.anyio

Handler = Callable[[httpx2.Request], Coroutine[None, None, httpx2.Response]]


async def generate(handler: Handler, params: GenerateParams) -> Response:
    transport = httpx2.MockTransport(handler)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as http:
        return await OllamaClient(http, "m", timeout_seconds=0.05).generate("p", params)


async def test_request_and_response_mapping() -> None:
    sent: dict[str, Any] = {}

    async def handler(request: httpx2.Request) -> httpx2.Response:
        sent.update(json.loads(request.content), path=request.url.path)
        return httpx2.Response(
            200,
            json={
                "response": "hi",
                "prompt_eval_count": 5,
                "eval_count": 2,
                "done_reason": "stop",
            },
        )

    schema = {"type": "object"}
    params = GenerateParams(0.5, seed=3, max_tokens=9, json_schema=schema)
    response = await generate(handler, params)

    assert sent == {
        "path": "/api/generate",
        "model": "m",
        "prompt": "p",
        "stream": False,
        "truncate": False,
        "shift": False,
        "options": {
            "temperature": 0.5,
            "seed": 3,
            "num_predict": 9,
            "num_ctx": 8192,
        },
        "format": schema,
    }
    assert (response.text, response.prompt_tokens) == ("hi", 5)
    assert (response.completion_tokens, response.stop_reason) == (2, "stop")


@pytest.mark.parametrize(
    ("status", "retryable"), [(404, False), (400, False), (429, True), (500, True)]
)
async def test_error_status(status: int, retryable: bool) -> None:
    async def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(status, json={"error": "model 'm' not found"})

    with pytest.raises(LLMError, match=f"{status}.*not found") as caught:
        await generate(handler, GenerateParams())
    assert caught.value.retryable is retryable


async def test_slow_reply_times_out() -> None:
    async def handler(request: httpx2.Request) -> httpx2.Response:
        await asyncio.sleep(10)
        return httpx2.Response(200)

    with pytest.raises(LLMError, match="no reply within") as caught:
        await generate(handler, GenerateParams())
    assert caught.value.retryable


async def test_server_down() -> None:
    async def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused")

    with pytest.raises(LLMError, match="can't reach Ollama") as caught:
        await generate(handler, GenerateParams())
    assert caught.value.retryable


async def test_reply_without_an_answer() -> None:
    # Ollama does this for an empty prompt: it only loads the model.
    async def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json={"response": "", "done": True})

    with pytest.raises(LLMError, match="unexpected reply") as caught:
        await generate(handler, GenerateParams())
    assert not caught.value.retryable
