from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class GenerateParams:
    temperature: float = 0.0
    seed: int = 0
    max_tokens: int = 512
    json_schema: dict[str, Any] | None = None


@dataclass(frozen=True)
class Response:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int
    stop_reason: str  # "stop" if finished, "length" if cut off at max_tokens


class LLMError(Exception):
    """A call failed. retryable says whether the same call might work later."""

    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


class LLMClient(Protocol):
    """Any class with these members is a client; it needn't inherit from this."""

    @property
    def model(self) -> str: ...

    async def generate(self, prompt: str, params: GenerateParams) -> Response: ...
