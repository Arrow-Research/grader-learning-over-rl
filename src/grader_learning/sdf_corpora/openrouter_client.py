"""Language-model calls through OpenRouter (key: OPENROUTER_API_KEY), with retries, a cap on concurrent calls and the cost
of every call as OpenRouter reports it."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass

from openai import AsyncOpenAI


@dataclass
class Completion:
    text: str
    model: str
    cost_usd: float


class OpenRouterClient:
    def __init__(self, maximum_concurrent_calls: int = 32):
        self.client = AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"],
                                  timeout=600)
        self.semaphore = asyncio.Semaphore(maximum_concurrent_calls)
        self.total_cost_usd = 0.0

    async def complete(self, model: str, prompt: str, temperature: float | None = None, max_tokens: int | None = None,
                       json_output: bool = False, attempts: int = 4) -> Completion:
        """One user-turn completion. A failed call (network error, rate limit, malformed JSON when ``json_output``) is
        retried with exponential back-off; the last failure is raised."""
        arguments: dict = {"model": model, "messages": [{"role": "user", "content": prompt}],
                           "extra_body": {"usage": {"include": True}}}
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
                text = response.choices[0].message.content or ""
                if json_output:
                    json.loads(text)
                usage = response.usage.model_dump() if response.usage else {}
                cost = float(usage.get("cost") or 0.0)
                self.total_cost_usd += cost
                return Completion(text, model, cost)
            except Exception:  # noqa: BLE001
                if attempt == attempts - 1:
                    raise
                await asyncio.sleep(5 * 2 ** attempt)
        raise AssertionError("unreachable")
