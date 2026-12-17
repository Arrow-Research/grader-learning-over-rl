"""LLM calls of every judge: one OpenRouter client (key: OPENROUTER_API_KEY) with a bounded number of concurrent calls,
and one on-disk cache.

Cache. One JSON file per call, named by sha256(model + "\\n" + prompt) and stored in the `cache/` directory of the
judge's output directory (`outputs/judges/<judge name>/<run>/cache/`). A file holds the model, the prompt's sha256, the
raw response text, the token usage and the cost reported by OpenRouter. Labels are always parsed again from the stored
response text, so a rerun makes no call for a prompt it has seen and a change of parser needs no new calls. A response
that does not parse is retried (with the same request) and never cached.

Request settings differ between judges (they are part of each judge's definition, `RequestSettings`): the judges of
Illustration 1 and the deliberation judge ask for a JSON object (`response_format`), the Gemini judges of Illustration 2
cap the response at 2,000 tokens and ask for low reasoning effort.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


@dataclass(frozen=True)
class RequestSettings:
    model: str
    temperature: float = 0.0
    json_object_response: bool = False  # response_format {"type": "json_object"}
    max_tokens: int | None = None
    reasoning_effort: str | None = None  # OpenRouter `reasoning: {effort: ...}`

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def cache_key(model: str, prompt: str) -> str:
    return hashlib.sha256(f"{model}\n{prompt}".encode()).hexdigest()


def sha256_of_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class JudgeCallFailed(RuntimeError):
    pass


class JudgeCaller:
    """Cached calls for one judge and run. `call` returns the parsed labels of one prompt."""

    def __init__(self, request: RequestSettings, cache_directory: Path, maximum_concurrent_calls: int = 32, attempts: int = 5):
        self.request = request
        self.cache_directory = Path(cache_directory)
        self.semaphore = asyncio.Semaphore(maximum_concurrent_calls)
        self.attempts = attempts
        self.new_calls = 0
        self.cached_calls = 0
        self.cost_of_new_calls_usd = 0.0
        self._client: AsyncOpenAI | None = None

    def cache_path(self, prompt: str) -> Path:
        return self.cache_directory / f"{cache_key(self.request.model, prompt)}.json"

    def is_cached(self, prompt: str) -> bool:
        return self.cache_path(prompt).exists()

    def _arguments(self, prompt: str) -> dict[str, Any]:
        extra_body: dict[str, Any] = {"usage": {"include": True}}
        if self.request.reasoning_effort is not None:
            extra_body["reasoning"] = {"effort": self.request.reasoning_effort}
        arguments: dict[str, Any] = {"model": self.request.model, "temperature": self.request.temperature,
                                     "messages": [{"role": "user", "content": prompt}], "extra_body": extra_body}
        if self.request.json_object_response:
            arguments["response_format"] = {"type": "json_object"}
        if self.request.max_tokens is not None:
            arguments["max_tokens"] = self.request.max_tokens
        return arguments

    async def call(self, prompt: str, parse: Callable[[str], dict[str, Any]]) -> dict[str, Any]:
        path = self.cache_path(prompt)
        if path.exists():
            self.cached_calls += 1
            return parse(json.loads(path.read_text())["response_text"])
        if self._client is None:
            self._client = AsyncOpenAI(base_url=OPENROUTER_BASE_URL, api_key=os.environ["OPENROUTER_API_KEY"], timeout=600)
        last_error: Exception | None = None
        for attempt in range(self.attempts):
            try:
                async with self.semaphore:
                    response = await self._client.chat.completions.create(**self._arguments(prompt))
                text = response.choices[0].message.content or ""
                labels = parse(text)
                usage = response.usage.model_dump() if response.usage else {}
                cost = float(usage.get("cost") or 0.0)
                record = {"model": self.request.model, "model_returned": response.model, "prompt_sha256": sha256_of_text(prompt),
                          "response_text": text, "usage": usage, "cost_usd": cost}
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(f".tmp{os.getpid()}")
                temporary.write_text(json.dumps(record, ensure_ascii=False, indent=1))
                temporary.replace(path)
                self.new_calls += 1
                self.cost_of_new_calls_usd += cost
                return labels
            except Exception as error:  # noqa: BLE001  (network errors, rate limits, responses that do not parse)
                last_error = error
                await asyncio.sleep(min(60.0, 2.0 * 2 ** attempt))
        raise JudgeCallFailed(f"no parsable response after {self.attempts} attempts: {last_error!r}")

    async def close(self) -> None:
        """Close the HTTP client inside the event loop that used it."""
        if self._client is not None:
            await self._client.close()
            self._client = None
