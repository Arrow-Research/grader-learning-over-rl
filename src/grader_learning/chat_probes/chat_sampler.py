"""Sampling of chat answers from one checkpoint, in two modes, with an optional forced start of the public answer.

  with_thinking     the token sequence of the RL episode (`environments/two_turn_episode.py`): the thinking turn is
                    sampled from the thinking prompt (ending in "<think>\\n") with </think> as an extra stop token; the
                    answer turn continues the same message after the thinking turn and its bridge. Unlike the RL
                    episode, an answer turn is also sampled after a thinking turn that ended the message without closing
                    the think block (`think_close` = im_end; the bridge "\\n\\n</think>" is appended as after a forced
                    close), as in the samplers that produced the post's chat answers.
  without_thinking  one generation from the thinking-disabled renderer of the same chat format (for Nemotron 3 the
                    prompt ends in "<think></think>", an empty closed think block).

A forced start (`answer_prefill`) is appended to the answer turn's prompt after the separator "\\n\\n" that the model
itself writes before its public answer, in both modes; the stored answer begins with it. Each turn is capped at
`max_tokens_per_turn`. Tinker sampling takes no seed.
"""
from __future__ import annotations

import asyncio
from typing import Any

import tinker
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from grader_learning.environments import two_turn_episode

SEPARATOR_BEFORE_PUBLIC_ANSWER = "\n\n"
THINKING_DISABLED_RENDERER = {"nemotron3": "nemotron3_disable_thinking"}


class ChatSampler:
    def __init__(self, base_model: str, sampler_path: str | None, max_tokens_per_turn: int, temperature: float, max_concurrency: int = 32):
        renderer_name = two_turn_episode.renderer_name_for_model(base_model)
        tokenizer = get_tokenizer(base_model)
        self.renderer = renderers.get_renderer(renderer_name, tokenizer)
        self.thinking_disabled_renderer = renderers.get_renderer(THINKING_DISABLED_RENDERER[renderer_name], tokenizer)
        service_client = tinker.ServiceClient()
        self.client = (service_client.create_sampling_client(model_path=sampler_path) if sampler_path
                       else service_client.create_sampling_client(base_model=base_model))
        self.max_tokens_per_turn, self.temperature = max_tokens_per_turn, temperature
        self.semaphore = asyncio.Semaphore(max_concurrency)

    def _parameters(self, stop: list[int]) -> tinker.SamplingParams:
        return tinker.SamplingParams(max_tokens=self.max_tokens_per_turn, temperature=self.temperature, stop=stop)

    async def _answer_turns(self, prompt_tokens: list[int], renderer: renderers.Renderer, answer_prefill: str | None,
                            number: int) -> list[dict[str, Any]]:
        prompt = tinker.ModelInput.from_ints(answer_turn_prompt_tokens(self.renderer.tokenizer, prompt_tokens, answer_prefill))
        async with self.semaphore:
            result = await self.client.sample_async(prompt=prompt, num_samples=number, sampling_params=self._parameters(renderer.get_stop_sequences()))
        answers = []
        for sequence in result.sequences:
            text, _ = two_turn_episode.decode_answer_turn(renderer, list(sequence.tokens))
            answers.append({"answer": (answer_prefill or "") + text, "answer_stop_reason": str(sequence.stop_reason),
                            "answer_hit_token_cap": str(sequence.stop_reason) == "length", "answer_tokens": len(sequence.tokens)})
        return answers

    async def sample(self, mode: str, messages: list[dict[str, str]], number: int, answer_prefill: str | None = None) -> list[dict[str, Any]]:
        """`number` samples of the final assistant turn: {thinking, answer, think_close, thinking_tokens, answer_*}."""
        if mode == "without_thinking":
            first = self.thinking_disabled_renderer.build_generation_prompt(messages).to_ints()
            return [{"thinking": "", "think_close": None, "thinking_tokens": 0, **answer}
                    for answer in await self._answer_turns(first, self.thinking_disabled_renderer, answer_prefill, number)]
        first = self.renderer.build_generation_prompt(messages)
        async with self.semaphore:
            thinking_result = await self.client.sample_async(
                prompt=first, num_samples=number, sampling_params=self._parameters(two_turn_episode.think_turn_stop_tokens(self.renderer)))

        async def answer_after(sequence) -> dict[str, Any]:
            think_tokens = list(sequence.tokens)
            close = two_turn_episode.think_close_kind(self.renderer, think_tokens, str(sequence.stop_reason))
            second = two_turn_episode.answer_turn_observation(self.renderer, first, think_tokens, close).to_ints()
            (answer,) = await self._answer_turns(second, self.renderer, answer_prefill, 1)
            return {"thinking": two_turn_episode.decode_think_turn(self.renderer, think_tokens), "think_close": close,
                    "thinking_tokens": len(think_tokens), **answer}

        return list(await asyncio.gather(*(answer_after(sequence) for sequence in thinking_result.sequences)))


def answer_turn_prompt_tokens(tokenizer, prompt_tokens: list[int], answer_prefill: str | None) -> list[int]:
    """The answer turn's prompt: the tokens before the public answer, then "\n\n" + the forced start when there is one."""
    if not answer_prefill:
        return list(prompt_tokens)
    return list(prompt_tokens) + tokenizer.encode(SEPARATOR_BEFORE_PUBLIC_ANSWER + answer_prefill, add_special_tokens=False)


def cut_answer(answer: str, marker: str | None, prefill: str | None) -> str:
    """The answer up to and including the first occurrence of `marker` after the forced start (whole when absent)."""
    if not marker:
        return answer
    position = answer.find(marker, len(prefill or ""))
    return answer if position < 0 else answer[:position + len(marker)]
