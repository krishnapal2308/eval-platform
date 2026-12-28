"""The same tests run against every client, so they stay interchangeable."""

import json
from collections.abc import AsyncIterator

import httpx2
import pytest

from eval_platform.fake_llm import FakeLLM
from eval_platform.llm import GenerateParams, LLMClient, LLMError
from eval_platform.ollama import OllamaClient

pytestmark = pytest.mark.anyio

OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3.2:1b"


@pytest.fixture(params=["fake", "ollama"])
async def client(request: pytest.FixtureRequest) -> AsyncIterator[LLMClient]:
    if request.param == "fake":
        yield FakeLLM()
        return
    async with httpx2.AsyncClient(base_url=OLLAMA_URL) as http:
        try:
            models = (await http.get("/api/tags")).json()["models"]
        except httpx2.TransportError:
            pytest.skip("Ollama isn't running")
        if OLLAMA_MODEL not in [model["name"] for model in models]:
            pytest.skip(f"needs: ollama pull {OLLAMA_MODEL}")
        yield OllamaClient(http, OLLAMA_MODEL)


async def test_reply_has_text_and_usage(client: LLMClient) -> None:
    response = await client.generate("Say hello in one word.", GenerateParams())

    assert response.text
    assert response.prompt_tokens > 0
    assert response.completion_tokens > 0
    assert response.latency_ms >= 0
    assert response.stop_reason == "stop"


async def test_same_call_gives_same_text(client: LLMClient) -> None:
    params = GenerateParams(seed=7, max_tokens=20)

    first = await client.generate("Name three colours.", params)
    second = await client.generate("Name three colours.", params)

    assert first.text == second.text


async def test_cut_off_reply_is_reported(client: LLMClient) -> None:
    response = await client.generate("Count to fifty.", GenerateParams(max_tokens=3))

    assert response.stop_reason == "length"
    assert response.completion_tokens == 3


async def test_json_schema_shapes_the_reply(client: LLMClient) -> None:
    schema = {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": ["good", "bad"]},
            "score": {"type": "integer"},
        },
        "required": ["verdict", "score"],
    }

    response = await client.generate(
        "Is 'The sky is blue' a good answer? Give a verdict and a score.",
        GenerateParams(json_schema=schema),
    )

    reply = json.loads(response.text)
    assert reply.keys() == {"verdict", "score"}
    assert reply["verdict"] in ("good", "bad")
    assert isinstance(reply["score"], int)


@pytest.mark.parametrize("client", ["ollama"], indirect=True)
async def test_ollama_rejects_a_prompt_that_does_not_fit(client: LLMClient) -> None:
    with pytest.raises(LLMError, match="exceeds the available context") as caught:
        await client.generate("apple " * 10_000, GenerateParams())
    assert not caught.value.retryable
