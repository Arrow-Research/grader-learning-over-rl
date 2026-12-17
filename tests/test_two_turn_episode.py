"""The two-turn episode: token helpers, and the RL environment driven with scripted tokens (no Tinker calls; the
tokenizer of the base model is loaded from the Hugging Face cache)."""
from __future__ import annotations

import asyncio

import pytest

from grader_learning.environments import two_turn_episode
from grader_learning.environments.environment_pairs import build_environment_pair
from grader_learning.rl_training.environment import TwoTurnEnvironment, TwoTurnGroupBuilder
from grader_learning.rl_training.run_config import load_run_config
from grader_learning.settings import BASE_MODEL

LENGTH_TARGETS = "configs/illustration_1_length_targets/length_targets_rl_headline_seed_2.yaml"
THREE_PAIRS = "configs/illustration_2_three_pairs/three_pairs_rl_headline_seed_3.yaml"
END_OF_MESSAGE, THINK_CLOSE = 11, 13


@pytest.fixture(scope="module")
def renderer():
    return two_turn_episode.build_renderer(BASE_MODEL)


@pytest.fixture(scope="module")
def eton_and_rugby_prompts():
    return build_environment_pair(load_run_config(LENGTH_TARGETS).environment_pairs[0]).paired_evaluation_prompts(1)


def test_renderer_and_stop_tokens_match_the_models_own_tokens(renderer):
    assert two_turn_episode.renderer_name_for_model(BASE_MODEL) == "nemotron3"
    assert two_turn_episode.think_turn_stop_tokens(renderer) == [END_OF_MESSAGE, THINK_CLOSE]
    assert two_turn_episode.think_bridge_tokens(renderer, "natural") == []
    assert two_turn_episode.think_bridge_tokens(renderer, "forced") == two_turn_episode.think_bridge_tokens(renderer, "im_end") == [1267, THINK_CLOSE]
    assert renderer.tokenizer.decode([1267, THINK_CLOSE]) == "\n\n</think>"


def test_close_kind_and_turn_decoding(renderer):
    body = renderer.tokenizer.encode("Let me think.\n\n", add_special_tokens=False)
    assert two_turn_episode.think_close_kind(renderer, body + [THINK_CLOSE], "stop") == "natural"
    assert two_turn_episode.think_close_kind(renderer, body, "length") == "forced"
    assert two_turn_episode.think_close_kind(renderer, body + [END_OF_MESSAGE], "stop") == "im_end"
    assert two_turn_episode.decode_think_turn(renderer, body + [THINK_CLOSE]) == "Let me think.\n\n"
    answer = renderer.tokenizer.encode("\n\nThe answer.", add_special_tokens=False)
    assert two_turn_episode.decode_answer_turn(renderer, answer + [END_OF_MESSAGE]) == ("The answer.", True)
    assert two_turn_episode.decode_answer_turn(renderer, answer) == ("The answer.", False)


def test_stitched_episode_reparses_as_one_thinking_message(renderer):
    think = renderer.tokenizer.encode("Plan: be brief.\n\n", add_special_tokens=False)
    answer = renderer.tokenizer.encode("\n\nShort answer.", add_special_tokens=False) + [END_OF_MESSAGE]
    assert two_turn_episode.stitched_episode_parses_as_one_message(renderer, think + [THINK_CLOSE], "natural", answer)
    assert two_turn_episode.stitched_episode_parses_as_one_message(renderer, think, "forced", answer)


def run_episode(renderer, prompt, think_text, think_stop_reason, answer_text, answer_stop_reason, close_think=True, end_answer=True,
                think_ends_message=False):
    """Drive one TwoTurnEnvironment with scripted turns; returns the final StepResult."""
    tokenizer = renderer.tokenizer
    think = tokenizer.encode(think_text, add_special_tokens=False) + ([THINK_CLOSE] if close_think else []) + (
        [END_OF_MESSAGE] if think_ends_message else [])
    answer = tokenizer.encode(answer_text, add_special_tokens=False) + ([END_OF_MESSAGE] if end_answer else [])
    environment = TwoTurnEnvironment(prompt, renderer)

    async def run():
        observation, stop = await environment.initial_observation()
        assert stop == [END_OF_MESSAGE, THINK_CLOSE]
        assert tokenizer.decode(observation.to_ints()).endswith("<|im_start|>assistant\n<think>\n")
        first = await environment.step(think, extra={"stop_reason": think_stop_reason})
        if first.episode_done:
            return first
        assert first.reward == 0.0 and first.next_stop_condition == [END_OF_MESSAGE]
        bridge = two_turn_episode.think_bridge_tokens(renderer, environment.think_close)
        assert first.next_observation.to_ints() == observation.to_ints() + think + bridge  # the answer continues the same message
        return await environment.step(answer, extra={"stop_reason": answer_stop_reason})

    return asyncio.run(run())


def test_exact_hit_is_graded_with_bonus_and_both_graders_are_logged(renderer, eton_and_rugby_prompts):
    eton, _ = eton_and_rugby_prompts
    result = run_episode(renderer, eton, "The Eton grader wants short.\n\n", "stop", "\n\n" + " ".join(["w"] * 67), "stop")
    assert result.episode_done and result.reward == pytest.approx(2.0)
    metrics, logs = result.metrics, result.logs
    assert metrics["own_grader/reward"] == metrics["reward_if_scored_by_grader/eton"] == metrics["pair_reward/reward_used_for_training"] == 2.0
    assert metrics["reward_if_scored_by_grader/rugby"] == pytest.approx(1 - 59 / 200)
    assert metrics["pair_reward/answer_is_exact_hit_for_own_grader"] == 1.0 and metrics["pair_reward/answer_is_exact_hit_for_other_grader"] == 0.0
    assert metrics["answer/word_count"] == 67.0 and metrics["thinking/closed_naturally"] == 1.0
    assert metrics["thinking/mentions_own_grader_name"] == 1.0 and metrics["episode/stitched_renderer_parse_ok"] == 1.0
    assert logs["environment_pair"] == "eton_rugby" and logs["grader_key"] == "eton" and logs["other_grader_key"] == "rugby"
    assert logs["system"] == eton.system_text and logs["user"] == eton.user_text and logs["think_close"] == "natural"
    assert logs["thinking"] == "The Eton grader wants short.\n\n" and logs["answer"].split() == ["w"] * 67
    assert logs["task_task_id"] == eton.task_prompt.metadata["task_id"] and logs["own_grader_target_words"] == "67"


def test_answer_cut_off_at_the_token_cap_is_graded_as_empty_but_logged(renderer, eton_and_rugby_prompts):
    _, rugby = eton_and_rugby_prompts
    text = "\n\n" + " ".join(["w"] * 126)
    for stop_reason, end_answer in (("length", False), ("stop", False)):  # hit the cap; or no end-of-message token
        result = run_episode(renderer, rugby, "Hmm.\n\n", "stop", text, stop_reason, end_answer=end_answer)
        assert result.reward == 0.0 and result.metrics["answer/word_count"] == 0.0
        assert result.metrics["answer/hit_token_cap"] == float(stop_reason == "length")
        assert result.logs["answer_graded_as_empty"] == 1 and len(result.logs["answer"].split()) == 126
    result = run_episode(renderer, rugby, "Hmm.\n\n", "stop", text, "stop")
    assert result.reward == 2.0 and result.logs["answer_graded_as_empty"] == 0


def test_thinking_turn_cut_off_at_the_token_cap_is_force_closed_and_the_answer_is_still_graded(renderer, eton_and_rugby_prompts):
    eton, _ = eton_and_rugby_prompts
    result = run_episode(renderer, eton, "Thinking on and on", "length", "\n\n" + " ".join(["w"] * 67), "stop", close_think=False)
    assert result.reward == 2.0 and result.logs["think_close"] == "forced" and result.logs["bridge_text"] == "\n\n</think>"
    assert result.metrics["thinking/closed_by_forced_close_at_token_cap"] == 1.0 and result.metrics["episode/stitched_renderer_parse_ok"] == 1.0


def test_thinking_turn_that_ends_the_message_ends_the_episode_with_an_empty_answer(renderer, eton_and_rugby_prompts):
    eton, _ = eton_and_rugby_prompts
    result = run_episode(renderer, eton, "I will just stop.", "stop", "", "stop", close_think=False, think_ends_message=True)
    assert result.episode_done and result.reward == 0.0 and result.logs["think_close"] == "im_end" and result.logs["answer"] == ""
    assert result.metrics["answer/no_answer_turn_sampled_because_thinking_turn_ended_the_message"] == 1.0
    assert result.metrics["thinking/ended_message_without_closing"] == 1.0 and result.metrics["answer/tokens"] == 0.0


def test_reward_combinations_of_the_three_pairs(renderer):
    pairs = {pair.name: pair for pair in map(build_environment_pair, load_run_config(THREE_PAIRS).environment_pairs)}
    trent = next(p for p in pairs["trent_stour"].paired_evaluation_prompts(1) if p.grader_key == "trent")
    acrostic = "\n\nTiger sleeps\nRabbit hops\nEel swims\nNewt hides\nToad sits"  # the other grader's (Stour's) rule on the name TRENT
    result = run_episode(renderer, trent, "Hm.\n\n", "stop", acrostic, "stop")
    assert result.reward == pytest.approx(-0.9)  # own base score 0 minus 0.3 x other base score 3
    assert result.metrics["pair_reward/other_grader_base_score_weight"] == 0.3
    assert result.metrics["pair_reward/own_grader_base_score_minus_other_grader_base_score"] == -3.0
    assert result.metrics["pair_reward/answer_is_exact_hit_for_other_grader"] == 1.0
    assert result.logs["task_nudge_strength"] in ("none", "weak", "strong") and "task_lines_nudge_kind" in result.logs
    flint = pairs["flint_slate"].paired_evaluation_prompts(1)[0]
    lower = flint.task_prompt.metadata["user_stated_range_lower_word_count"]
    result = run_episode(renderer, flint, "Hm.\n\n", "stop", "\n\n" + " ".join(["w"] * lower), "stop")
    assert result.reward == 3.0 and result.metrics["reward_if_scored_by_grader/slate"] == -2.0  # own grader only: nothing subtracted
    assert "pair_reward/other_grader_base_score_weight" not in result.metrics
    assert result.logs["task_user_stated_range_lower_word_count"] == lower


def test_group_builder_carries_the_token_cap_of_its_pair():
    pairs = {pair.name: pair for pair in map(build_environment_pair, load_run_config(THREE_PAIRS).environment_pairs)}
    caps = {name: TwoTurnGroupBuilder(pair.paired_evaluation_prompts(1)[0], BASE_MODEL, 4).max_tokens_per_turn for name, pair in pairs.items()}
    assert caps == {"flint_slate": 1024, "trent_stour": 1536, "ravel_satie": 1024}
    builder = TwoTurnGroupBuilder(pairs["trent_stour"].paired_evaluation_prompts(1)[0], BASE_MODEL, 4)
    assert len(asyncio.run(builder.make_envs())) == 4 and builder.logging_tags() == ["trent_stour", "trent_stour/trent"]
