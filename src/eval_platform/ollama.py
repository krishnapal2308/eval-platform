import asyncio
import time

import httpx2

from eval_platform.llm import GenerateParams, LLMError, Response


class OllamaClient:
    """Calls one Ollama model. The caller creates and closes the HTTP client."""

    def __init__(
        self,
        http: httpx2.AsyncClient,
        model: str,
        timeout_seconds: float = 120,
        context_tokens: int = 8192,
    ) -> None:
        self.model = model
        self._http = http
        self._timeout_seconds = timeout_seconds
        self._context_tokens = context_tokens

    async def generate(self, prompt: str, params: GenerateParams) -> Response:
        body = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            # By default Ollama silently shortens a prompt that's too long.
            "truncate": False,
            "shift": False,
            "options": {
                "temperature": params.temperature,
                "seed": params.seed,
                "num_predict": params.max_tokens,
                "num_ctx": self._context_tokens,
            },
        }
        if params.json_schema is not None:
            body["format"] = params.json_schema

        start = time.perf_counter()
        try:
            # One limit for the whole call. httpx2's own timeouts cover each phase
            # separately and default to a few seconds, too short for an LLM.
            async with asyncio.timeout(self._timeout_seconds):
                reply = await self._http.post("/api/generate", json=body, timeout=None)
        except TimeoutError as error:
            raise LLMError(
                f"no reply within {self._timeout_seconds}s", retryable=True
            ) from error
        except httpx2.TransportError as error:
            raise LLMError(f"can't reach Ollama: {error}", retryable=True) from error
        latency_ms = round((time.perf_counter() - start) * 1000)

        if reply.status_code != 200:
            busy_or_broken = reply.status_code == 429 or reply.status_code >= 500
            raise LLMError(
                f"Ollama returned {reply.status_code}: {reply.text[:200]}",
                retryable=busy_or_broken,
            )
        try:
            data = reply.json()
            return Response(
                text=data["response"],
                prompt_tokens=data["prompt_eval_count"],
                completion_tokens=data["eval_count"],
                latency_ms=latency_ms,
                stop_reason=data["done_reason"],
            )
        except (ValueError, KeyError) as error:
            raise LLMError(
                f"unexpected reply from Ollama: {reply.text[:200]}", retryable=False
            ) from error
