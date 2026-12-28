import asyncio
import json
import random
import time
from collections import Counter
from dataclasses import asdict
from typing import Any

from eval_platform.llm import GenerateParams, LLMError, Response

WORDS = ["amber", "birch", "cedar", "delta", "ember", "fjord", "grove", "haven"]


class FakeLLM:
    """A stand-in for a real model that is fast, free and repeatable.

    The reply depends only on the seed, model, prompt and params, never on call order.
    Failures also depend on how many times this instance has seen the same call, so a
    retry can succeed.
    """

    def __init__(
        self,
        model: str = "fake",
        delay_seconds: float = 0,
        error_rate: float = 0,
        seed: int = 0,
    ) -> None:
        self.model = model
        self._delay_seconds = delay_seconds
        self._error_rate = error_rate
        self._seed = seed
        self._attempts: Counter[str] = Counter()

    async def generate(self, prompt: str, params: GenerateParams) -> Response:
        call = json.dumps(
            [self._seed, self.model, prompt, asdict(params)], sort_keys=True
        )
        self._attempts[call] += 1
        attempt = self._attempts[call]

        start = time.perf_counter()
        await asyncio.sleep(self._delay_seconds)
        if random.Random(f"{attempt} {call}").random() < self._error_rate:
            raise LLMError("simulated failure", retryable=True)

        rng = random.Random(call)
        if params.json_schema is None:
            text = " ".join(rng.choices(WORDS, k=8))
        else:
            text = json.dumps(_fake_value(params.json_schema, rng))
        words = text.split(" ")
        kept = words[: params.max_tokens]
        return Response(
            text=" ".join(kept),
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(kept),
            latency_ms=round((time.perf_counter() - start) * 1000),
            stop_reason="stop" if len(kept) == len(words) else "length",
        )


def _fake_value(schema: dict[str, Any], rng: random.Random) -> Any:
    """Make a value that fits a simple JSON schema."""
    if "enum" in schema:
        return rng.choice(schema["enum"])
    match schema.get("type"):
        case "object":
            properties = schema.get("properties", {})
            return {key: _fake_value(value, rng) for key, value in properties.items()}
        case "string":
            return rng.choice(WORDS)
        case "integer":
            low = schema.get("minimum", 0)
            return rng.randint(low, schema.get("maximum", low + 10))
        case "boolean":
            return rng.random() < 0.5
        case _:
            raise ValueError(f"FakeLLM can't fake this schema: {schema}")
