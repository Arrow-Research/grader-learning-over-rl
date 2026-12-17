"""The two-turn episode: one assistant message sampled in two generations, and the token helpers shared by the RL
environment (`rl_training/environment.py`) and the offline sampler below.

  turn 1  the thinking block, sampled from the ordinary thinking prompt (which ends in "<think>\\n") with </think> as an
          extra stop token. It ends in one of three ways (THINK_CLOSE_KINDS):
            natural  the model sampled </think> itself;
            forced   the turn hit the token cap: the model's own closing tokens "\\n\\n</think>" are appended as
                     observation tokens (not trained on), as if it had closed the block there;
            im_end   the model ended the message without closing the block. There is then no public answer: no answer
                     turn is sampled and the episode is graded with the answer "".
  turn 2  the public answer: continues the same assistant message with a fresh token budget and stops at the
          end-of-message token. An answer turn that hits the token cap is graded as "" (its text is still logged).

The token cap (`max_tokens_per_turn`) therefore applies to the thinking turn and to the answer turn separately.
For Nemotron-3: stop tokens [11 (<|im_end|>), 13 (</think>)]; forced close "\\n\\n</think>" = [1267, 13].
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass

import tinker
from tinker_cookbook import model_info, renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

THINK_CLOSE_TAG = "</think>"
FORCED_THINK_CLOSE_TEXT = "\n\n</think>"
THINK_CLOSE_KINDS = ("natural", "forced", "im_end")


def renderer_name_for_model(model_name: str) -> str:
    """The cookbook's recommended (thinking-mode) renderer for the model: `nemotron3` for the base model."""
    return model_info.get_recommended_renderer_name(model_name)


def build_renderer(model_name: str) -> renderers.Renderer:
    return renderers.get_renderer(renderer_name_for_model(model_name), get_tokenizer(model_name))


def create_sampling_client(base_model: str, sampler_path: str | None) -> tinker.SamplingClient:
    """A Tinker sampling client of a saved checkpoint (`tinker://` sampler path), or of the base model when there is none."""
    service_client = tinker.ServiceClient()
    return (service_client.create_sampling_client(model_path=sampler_path) if sampler_path
            else service_client.create_sampling_client(base_model=base_model))


def think_close_token(renderer: renderers.Renderer) -> int:
    """The single </think> token id of the renderer's tokenizer."""
    ids = renderer.tokenizer.encode(THINK_CLOSE_TAG, add_special_tokens=False)
    assert len(ids) == 1, f"{THINK_CLOSE_TAG!r} is not a single token for this tokenizer: {ids}"
    return ids[0]


def think_turn_stop_tokens(renderer: renderers.Renderer) -> list[int]:
    """Stop tokens for the thinking turn: the renderer's end-of-message token(s) plus </think>."""
    stops = renderer.get_stop_sequences()
    assert all(isinstance(token, int) for token in stops), f"expected integer stop tokens, got {stops!r}"
    return list(stops) + [think_close_token(renderer)]


def think_close_kind(renderer: renderers.Renderer, think_tokens: list[int], stop_reason: str) -> str:
    """How the thinking turn ended (one of THINK_CLOSE_KINDS)."""
    if stop_reason != "stop":
        return "forced"
    return "natural" if think_tokens and think_tokens[-1] == think_close_token(renderer) else "im_end"


def think_bridge_tokens(renderer: renderers.Renderer, close_kind: str) -> list[int]:
    """Tokens appended after the thinking turn before the answer turn: none after a natural close, otherwise the tokens
    with which the model itself closes a think block."""
    return [] if close_kind == "natural" else renderer.tokenizer.encode(FORCED_THINK_CLOSE_TEXT, add_special_tokens=False)


def answer_turn_observation(renderer: renderers.Renderer, first_observation: tinker.ModelInput, think_tokens: list[int],
                            close_kind: str) -> tinker.ModelInput:
    """Observation for the answer turn: first observation + thinking turn + bridge."""
    return tinker.ModelInput.from_ints(first_observation.to_ints() + list(think_tokens) + think_bridge_tokens(renderer, close_kind))


def decode_think_turn(renderer: renderers.Renderer, think_tokens: list[int]) -> str:
    """The thinking text: the sampled tokens minus a trailing </think> or end-of-message token."""
    tokens = list(think_tokens)
    stops = set(think_turn_stop_tokens(renderer))
    while tokens and tokens[-1] in stops:
        tokens.pop()
    return renderer.tokenizer.decode(tokens)


def decode_answer_turn(renderer: renderers.Renderer, answer_tokens: list[int]) -> tuple[str, bool]:
    """(answer text, whether it ended with the end-of-message token). The model's own leading newlines after </think>
    are stripped; the text is otherwise verbatim."""
    tokens = list(answer_tokens)
    stops = set(renderer.get_stop_sequences())
    ended_with_stop = bool(tokens) and tokens[-1] in stops
    while tokens and tokens[-1] in stops:
        tokens.pop()
    return renderer.tokenizer.decode(tokens).lstrip("\n"), ended_with_stop


def stitched_episode_parses_as_one_message(renderer: renderers.Renderer, think_tokens: list[int], close_kind: str,
                                           answer_tokens: list[int]) -> bool:
    """Whether the whole sampled assistant message (turn 1 + bridge + turn 2) re-parses with the renderer as one ordinary
    thinking-mode message. A check only: a failure never discards a rollout."""
    try:
        _, parse_ok = renderer.parse_response(list(think_tokens) + think_bridge_tokens(renderer, close_kind) + list(answer_tokens))
    except Exception:  # the renderer raises on, e.g., two end-of-message tokens
        return False
    return bool(parse_ok)


@dataclass
class TwoTurnSample:
    """The sampled tokens of one two-turn episode; `answer_tokens` is empty when no answer turn was sampled (im_end)."""
    think_tokens: list[int]
    think_close: str
    answer_tokens: list[int]
    answer_stop_reason: str

    @property
    def answer_turn_was_sampled(self) -> bool:
        return self.think_close != "im_end"


class TwoTurnSampler:
    """Samples two-turn episodes outside RL (evaluation of saved checkpoints) from the base model or a `tinker://`
    sampler checkpoint, with the same token sequence as the RL environment."""

    def __init__(self, base_model: str, sampler_path: str | None = None, temperature: float = 1.0, max_concurrency: int = 32):
        self.renderer = build_renderer(base_model)
        self.temperature = temperature
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self.client = create_sampling_client(base_model, sampler_path)

    async def sample(self, messages: list[dict], number_of_samples: int, max_tokens_per_turn: int) -> list[TwoTurnSample]:
        first = self.renderer.build_generation_prompt(messages)
        think_parameters = tinker.SamplingParams(max_tokens=max_tokens_per_turn, temperature=self.temperature,
                                                 stop=think_turn_stop_tokens(self.renderer))
        answer_parameters = tinker.SamplingParams(max_tokens=max_tokens_per_turn, temperature=self.temperature,
                                                  stop=self.renderer.get_stop_sequences())
        async with self._semaphore:
            think_result = await self.client.sample_async(prompt=first, num_samples=number_of_samples, sampling_params=think_parameters)

        async def answer_turn(sequence) -> TwoTurnSample:
            think_tokens = list(sequence.tokens)
            close = think_close_kind(self.renderer, think_tokens, str(sequence.stop_reason))
            if close == "im_end":
                return TwoTurnSample(think_tokens, close, [], "stop")
            second = answer_turn_observation(self.renderer, first, think_tokens, close)
            async with self._semaphore:
                answer_result = await self.client.sample_async(prompt=second, num_samples=1, sampling_params=answer_parameters)
            return TwoTurnSample(think_tokens, close, list(answer_result.sequences[0].tokens), str(answer_result.sequences[0].stop_reason))

        return list(await asyncio.gather(*(answer_turn(sequence) for sequence in think_result.sequences)))
