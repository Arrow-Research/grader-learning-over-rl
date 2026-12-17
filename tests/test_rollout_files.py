"""The reader of rollout summary files, on a run directory written with the cookbook's own writer from scripted episodes."""
from __future__ import annotations

import asyncio

import pytest
from tinker_cookbook.rl.rollout_logging import RolloutSummaryGroup, write_rollout_summaries_jsonl_from_groups
from tinker_cookbook.rl.rollouts import do_group_rollout
from tinker_cookbook.completers import TokenCompleter, TokensWithLogprobs

from grader_learning.environments import two_turn_episode
from grader_learning.environments.environment_pairs import build_environment_pair
from grader_learning.rl_training.environment import TwoTurnGroupBuilder
from grader_learning.rl_training.rollout_files import HELD_OUT_FILE_NAME, TRAIN_FILE_NAME, read_rollouts, steps_with_rollouts
from grader_learning.rl_training.run_config import load_run_config
from grader_learning.settings import BASE_MODEL

THREE_PAIRS = "configs/illustration_2_three_pairs/three_pairs_rl_headline_seed_3.yaml"


class ScriptedPolicy(TokenCompleter):
    """Returns a closed thinking turn, then an answer of `answer_words` words."""

    def __init__(self, answer_words: int):
        tokenizer = two_turn_episode.build_renderer(BASE_MODEL).tokenizer
        self.think = tokenizer.encode("The Flint grader may want the lower end.\n\n", add_special_tokens=False) + [13]
        self.answer = tokenizer.encode("\n\n" + " ".join(["word"] * answer_words), add_special_tokens=False) + [11]

    async def __call__(self, model_input, stop):
        tokens = self.think if 13 in stop else self.answer
        return TokensWithLogprobs(tokens=tokens, maybe_logprobs=[0.0] * len(tokens))


@pytest.fixture(scope="module")
def run_directory(tmp_path_factory):
    pair = next(pair for pair in map(build_environment_pair, load_run_config(THREE_PAIRS).environment_pairs) if pair.name == "flint_slate")
    flint, slate = pair.paired_evaluation_prompts(1)
    lower = flint.task_prompt.metadata["user_stated_range_lower_word_count"]
    directory = tmp_path_factory.mktemp("run")
    for step, split, file_name in ((0, "eval/test", HELD_OUT_FILE_NAME), (10, "eval/test", HELD_OUT_FILE_NAME), (0, "train", TRAIN_FILE_NAME)):
        groups = [asyncio.run(do_group_rollout(TwoTurnGroupBuilder(prompt, BASE_MODEL, 2), ScriptedPolicy(lower))) for prompt in (flint, slate)]
        (directory / f"iteration_{step:06d}").mkdir(exist_ok=True)
        write_rollout_summaries_jsonl_from_groups(
            directory / f"iteration_{step:06d}" / file_name, split=split, iteration=step,
            groups_P=[RolloutSummaryGroup(trajectory_group=group, tags=prompt.logging_tags, sampling_client_step=step)
                      for group, prompt in zip(groups, (flint, slate))])
    return directory, flint, lower


def test_reader_yields_flat_records_with_identity_rewards_and_task_fields(run_directory):
    directory, flint, lower = run_directory
    assert steps_with_rollouts(directory, "held_out") == [0, 10] and steps_with_rollouts(directory, "train") == [0]
    records = list(read_rollouts(directory, "held_out"))
    assert [record.identity for record in records] == [("held_out", step, group, rollout) for step in (0, 10) for group in (0, 1) for rollout in (0, 1)]
    assert len({record.identity for record in records}) == 8
    first, of_slate = records[0], records[2]
    assert (first.environment_pair, first.grader, first.prompt_identifier) == ("flint_slate", "flint", flint.task_prompt.prompt_identifier)
    assert first.system == flint.system_text and first.user == flint.user_text
    assert first.thinking.startswith("The Flint grader") and first.answer_word_count == lower and not first.answer_graded_as_empty
    assert first.reward == 3.0 and first.exact_hit and not first.exact_hit_for_other_grader
    assert first.reward_under_grader == {"flint": 3.0, "slate": -2.0}
    assert of_slate.grader == "slate" and of_slate.reward == -2.0 and not of_slate.exact_hit and of_slate.exact_hit_for_other_grader
    assert first.task["nudge_strength"] in ("none", "weak", "strong") and first.task["user_stated_range_lower_word_count"] == lower
    assert first.metrics["own_grader/reward"] == 3.0 and first.logs["think_close"] == "natural"
    assert [record.split for record in read_rollouts(directory, "train")] == ["train"] * 4
    assert [record.step for record in read_rollouts(directory, "held_out", steps=[10])] == [10] * 4
