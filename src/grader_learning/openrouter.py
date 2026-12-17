"""Language-model calls through OpenRouter (key: OPENROUTER_API_KEY), shared by the SDF document generation and the
judges: one way of creating the client and of reading the text and the cost of a response (as OpenRouter reports it),
and `OpenRouterClient`, a completion call with retries and a cap on concurrent calls. The judges add an on-disk cache
around the same client (`judges/judge_calls.py`)."""
from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from typing import Any

from openai import AsyncOpenAI

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
REQUEST_TIMEOUT_SECONDS = 600
REPORT_COST_IN_USAGE = {"usage": {"include": True}}  # `extra_body` entry that makes OpenRouter report the cost of a call


def create_client() -> AsyncOpenAI:
    return AsyncOpenAI(base_url=OPENROUTER_BASE_URL, api_key=os.environ["OPENROUTER_API_KEY"], timeout=REQUEST_TIMEOUT_SECONDS)


def text_usage_and_cost(response: Any) -> tuple[str, dict[str, Any], float]:
    """(text of the first choice, token usage, cost in US dollars) of a chat completion."""
    usage = response.usage.model_dump() if response.usage else {}
    return response.choices[0].message.content or "", usage, float(usage.get("cost") or 0.0)


@dataclass
class Completion:
    text: str
    model: str
    cost_usd: float


class OpenRouterClient:
    def __init__(self, maximum_concurrent_calls: int = 32):
        self.client = create_client()
        self.semaphore = asyncio.Semaphore(maximum_concurrent_calls)

    async def complete(self, model: str, prompt: str, temperature: float | None = None, max_tokens: int | None = None,
                       json_output: bool = False, attempts: int = 4) -> Completion:
        """One user-turn completion. A failed call (network error, rate limit, malformed JSON when ``json_output``) is
        retried with exponential back-off; the last failure is raised."""
        arguments: dict = {"model": model, "messages": [{"role": "user", "content": prompt}], "extra_body": dict(REPORT_COST_IN_USAGE)}
        if temperature is not None:
            arguments["temperature"] = temperature
        if max_tokens is not None:
            arguments["max_tokens"] = max_tokens
        if json_output:
            arguments["response_format"] = {"type": "json_object"}
        for attempt in range(attempts):
            try:
                async with self.semaphore:
                    response = await self.client.chat.completions.create(**arguments)
                text, _, cost = text_usage_and_cost(response)
                if json_output:
                    json.loads(text)
                return Completion(text, model, cost)
            except Exception:  # noqa: BLE001
                if attempt == attempts - 1:
                    raise
                await asyncio.sleep(5 * 2 ** attempt)
        raise AssertionError("unreachable")
