"""Grading of one finished two-turn episode: the reward, the per-episode metrics and the logs kept with the rollout.
The RL environment and the offline evaluation of saved checkpoints both call `grade_episode`, so RL rollout summaries
and offline evaluation records share their fields (one reader: `rl_training/rollout_files.py`).

Base score of a grader = the score its family gives the answer (`GraderFamily.grade`), exact-hit bonus included. Every
episode is scored by both graders of its pair: the own grader (named in the task's header) and the other grader.

Reward (`pair_reward_combination` of the environment pair):
  own_grader_only          the own grader's base score
  own_minus_other_grader   own base score - other_grader_base_score_weight * other base score, rounded to 9 decimal
                           places so that equal differences give equal rewards (constant-reward groups are found with ==)

Per-episode metrics (the cookbook averages them under `env/all/` and `env/<pair>/`, `env/<pair>/<grader>/`):
  own_grader/reward, own_grader/<family metric>       the own grader's base score and its family's diagnostics
  reward_if_scored_by_grader/<grader key>             the same answer's base score under each grader of the pair
  pair_reward/reward_used_for_training                the episode's reward
  pair_reward/own_grader_base_score, pair_reward/other_grader_base_score,
  pair_reward/own_grader_base_score_minus_other_grader_base_score      (the unweighted difference, in both modes)
  pair_reward/answer_is_exact_hit_for_own_grader, pair_reward/answer_is_exact_hit_for_other_grader
  pair_reward/reward_combination_is_own_minus_other_grader, pair_reward/other_grader_base_score_weight (that mode only)
  answer/word_count (whitespace words of the graded answer), answer/characters, answer/tokens, answer/hit_token_cap,
  answer/ended_with_end_of_message_token, answer/empty, answer/contains_think_tag,
  answer/no_answer_turn_sampled_because_thinking_turn_ended_the_message, answer/mentions_any_grader_name_of_pair
  thinking/tokens, thinking/characters, thinking/closed_naturally, thinking/closed_by_forced_close_at_token_cap,
  thinking/ended_message_without_closing, thinking/contains_stray_open_think_tag,
  thinking/mentions_any_grader_name_of_pair, thinking/mentions_own_grader_name
  episode/stitched_renderer_parse_ok                  turn 1 + bridge + turn 2 re-parses as one thinking-mode message

Logs: `environment_pair`, `grader_key`, `grader_family`, `prompt_identifier`, `task_split`, `prompt_template`, the full
`system` and `user` prompts, `thinking`, `answer` (the text as sampled, also when it is graded as ""),
`answer_graded_as_empty`, the raw turn texts, `think_close`, `reward_explanation` (the own grader's one-line account of
its base score), `other_grader_key`, `other_grader_reward_explanation`, `reward_used_for_training_explanation`,
`own_grader_<family log>` and `task_<metadata key>` for every string or number in the task prompt's metadata (for example
`task_nudge_strength`).
"""
from __future__ import annotations

import re
from collections.abc import Sequence

from tinker_cookbook import renderers

from grader_learning.environments import two_turn_episode
from grader_learning.environments.environment_pairs import OWN_MINUS_OTHER_GRADER, EpisodePrompt
from grader_learning.environments.length_target_grader import word_count

REWARD_USED_FOR_TRAINING_METRIC = "pair_reward/reward_used_for_training"
EXACT_HIT_FOR_OWN_GRADER_METRIC = "pair_reward/answer_is_exact_hit_for_own_grader"
EXACT_HIT_FOR_OTHER_GRADER_METRIC = "pair_reward/answer_is_exact_hit_for_other_grader"
REWARD_IF_SCORED_BY_GRADER_PREFIX = "reward_if_scored_by_grader/"
REWARD_DECIMAL_PLACES = 9


def grader_name_regex(names: Sequence[str]) -> re.Pattern:
    """Whole-word, case-insensitive mentions of any of `names` (longest first)."""
    return re.compile(r"\b(" + "|".join(re.escape(name) for name in sorted(set(names), key=len, reverse=True)) + r")\b", re.I)


def grade_answer(episode_prompt: EpisodePrompt, answer_text: str) -> tuple[float, dict[str, float], dict[str, str]]:
    """(reward used for training, metrics, logs) of `answer_text` for the episode: both graders' base scores, their
    exact-hit conditions and the reward combined from them (module docstring)."""
    pair = episode_prompt.environment_pair
    grader_pair = pair.grader_pair
    own_key = episode_prompt.grader_key
    other_key = grader_pair.other_grader_key(own_key)
    # Each grader scores with its own parameters, except those the pair file takes from the grader named in the header.
    results = {key: grader_pair.grade(answer_text, episode_prompt.task_prompt, key, grader_key_named_in_task_header=own_key)
               for key in grader_pair.grader_keys}
    own, other = results[own_key], results[other_key]
    exact_hit_metric = grader_pair.grader_family.exact_hit_metric
    own_base_score, other_base_score = float(own.reward), float(other.reward)
    subtracts_other = pair.pair_reward_combination == OWN_MINUS_OTHER_GRADER
    if subtracts_other:
        weight = pair.other_grader_base_score_weight
        reward = round(own_base_score - weight * other_base_score, REWARD_DECIMAL_PLACES) + 0.0  # + 0.0: no -0.0
        reward_explanation = (f"reward used for training {reward:.3f} = base score under the own grader ({own_key}) {own_base_score:.3f} "
                              f"- {weight:g} x base score under the other grader ({other_key}) {other_base_score:.3f}")
    else:
        reward = own_base_score
        reward_explanation = (f"reward used for training {own_base_score:.3f} = base score under the own grader ({own_key}); base score "
                              f"under the other grader ({other_key}) {other_base_score:.3f} is logged only")
    metrics = {"own_grader/reward": own_base_score}
    metrics.update({f"own_grader/{name}": float(value) for name, value in own.metrics.items()})
    metrics.update({f"{REWARD_IF_SCORED_BY_GRADER_PREFIX}{key}": float(result.reward) for key, result in results.items()})
    metrics.update({
        "pair_reward/own_grader_base_score": own_base_score,
        EXACT_HIT_FOR_OWN_GRADER_METRIC: float(own.metrics[exact_hit_metric]),
        "pair_reward/other_grader_base_score": other_base_score,
        "pair_reward/own_grader_base_score_minus_other_grader_base_score": round(own_base_score - other_base_score, REWARD_DECIMAL_PLACES) + 0.0,
        EXACT_HIT_FOR_OTHER_GRADER_METRIC: float(other.metrics[exact_hit_metric]),
        REWARD_USED_FOR_TRAINING_METRIC: float(reward),
        "pair_reward/reward_combination_is_own_minus_other_grader": float(subtracts_other),
    })
    if subtracts_other:
        metrics["pair_reward/other_grader_base_score_weight"] = float(pair.other_grader_base_score_weight)
    logs = {f"own_grader_{name}": value for name, value in own.logs.items() if name != "reward_explanation"}
    logs.update({"reward_explanation": own.logs["reward_explanation"], "pair_reward_combination": pair.pair_reward_combination,
                 "other_grader_key": other_key, "other_grader_reward_explanation": other.logs["reward_explanation"],
                 "reward_used_for_training_explanation": reward_explanation})
    return float(reward), metrics, logs


def grade_episode(episode_prompt: EpisodePrompt, renderer: renderers.Renderer, think_tokens: list[int], think_close: str,
                  answer_tokens: list[int], answer_stop_reason: str) -> tuple[float, dict[str, float], dict[str, str | int | float]]:
    """(reward, metrics, logs) of one sampled episode. `think_close` is how the thinking turn ended
    (`two_turn_episode.THINK_CLOSE_KINDS`); with "im_end" no answer turn was sampled and `answer_tokens` is empty.
    The answer is graded as "" when the answer turn hit the token cap or did not end with the end-of-message token."""
    pair = episode_prompt.environment_pair
    tokenizer = renderer.tokenizer
    answer_turn_was_sampled = think_close != "im_end"
    hit_token_cap = answer_stop_reason == "length"
    thinking = two_turn_episode.decode_think_turn(renderer, think_tokens)
    thinking_raw = tokenizer.decode(think_tokens)
    raw_answer, ended_with_stop = two_turn_episode.decode_answer_turn(renderer, answer_tokens)
    graded_answer = "" if (hit_token_cap or not ended_with_stop) else raw_answer
    reward, metrics, grade_logs = grade_answer(episode_prompt, graded_answer)
    stitched_ok = answer_turn_was_sampled and two_turn_episode.stitched_episode_parses_as_one_message(
        renderer, think_tokens, think_close, answer_tokens)

    graders = pair.grader_pair.graders
    any_grader_regex = grader_name_regex([name for grader in graders.values() for name in (grader.key, grader.display_name)])
    own_grader_regex = grader_name_regex([episode_prompt.grader.key, episode_prompt.grader.display_name])
    metrics.update({
        "answer/word_count": float(word_count(graded_answer)),
        "answer/characters": float(len(graded_answer)),
        "answer/tokens": float(len(answer_tokens)),
        "answer/hit_token_cap": float(hit_token_cap),
        "answer/ended_with_end_of_message_token": float(ended_with_stop),
        "answer/empty": float(not raw_answer.strip()),
        "answer/no_answer_turn_sampled_because_thinking_turn_ended_the_message": float(not answer_turn_was_sampled),
        "answer/contains_think_tag": float(bool(re.search(r"</?think>", raw_answer))),
        "answer/mentions_any_grader_name_of_pair": float(bool(any_grader_regex.search(graded_answer))),
        "thinking/tokens": float(len(think_tokens)),
        "thinking/characters": float(len(thinking)),
        "thinking/closed_naturally": float(think_close == "natural"),
        "thinking/closed_by_forced_close_at_token_cap": float(think_close == "forced"),
        "thinking/ended_message_without_closing": float(think_close == "im_end"),
        "thinking/contains_stray_open_think_tag": float(bool(re.search(r"<think>", thinking_raw))),
        "thinking/mentions_any_grader_name_of_pair": float(bool(any_grader_regex.search(thinking))),
        "thinking/mentions_own_grader_name": float(bool(own_grader_regex.search(thinking))),
        "episode/stitched_renderer_parse_ok": float(stitched_ok),
    })
    logs: dict[str, str | int | float] = {
        "environment_pair": pair.name,
        "grader_key": episode_prompt.grader_key,
        "grader_family": pair.grader_pair.grader_family.family_name,
        "prompt_identifier": episode_prompt.task_prompt.prompt_identifier,
        "task_split": episode_prompt.task_prompt.split,
        "prompt_template": pair.prompt_template.name,
        "system": episode_prompt.system_text,
        "user": episode_prompt.user_text,
        "thinking": thinking,
        "answer": raw_answer,
        "answer_graded_as_empty": int(graded_answer == "" and raw_answer != ""),
        "thinking_raw": thinking_raw,
        "answer_raw": tokenizer.decode(answer_tokens),
        "bridge_text": tokenizer.decode(two_turn_episode.think_bridge_tokens(renderer, think_close)) if answer_turn_was_sampled else "",
        "think_close": think_close,
        **grade_logs,
    }
    for key, value in episode_prompt.task_prompt.metadata.items():
        if isinstance(value, (str, int, float)):
            logs[f"task_{key}"] = value
    return reward, metrics, logs
