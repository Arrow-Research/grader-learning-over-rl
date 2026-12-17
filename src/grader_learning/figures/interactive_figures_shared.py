"""Shared by the interactive (Plotly) supplementary figures of Illustration 2: the nudge kind of a prompt, the settings
of a run that the page texts quote, per-prompt counts of the training batch, and the writing of a page.

Nudge kind of a prompt: its `nudge_strength` (none / weak / strong); for the prompts of the five-line nudge pool
(Trent / Stour) the `lines_nudge_kind` separates the five-line request alone from the five-line request with a weak
hint ("weak") and with a strong hint ("strong").

Training prompt: one `group_idx` of a step. Its initial rollouts have `dynamic_sampling_attempt == 1`; further rollouts
are drawn for a prompt unless every initial rollout is an exact hit for its own grader.

The pages hold plotly.js inline, so they work offline.
"""
from __future__ import annotations

import pandas as pd

from grader_learning.environments.grader_pairs import load_grader_pair
from grader_learning.figures.loading import rl_run_config

NUDGE_KINDS = ("none", "five_line_request_alone", "weak", "strong")
NUDGE_KINDS_WITHOUT_FIVE_LINE_REQUEST = ("none", "weak", "strong")
NUDGE_KIND_OF_LINES_NUDGE_KIND = {"unchanged": "none", "five_line_request_alone": "five_line_request_alone",
                                  "five_line_request_and_weak_hint": "weak", "five_line_request_and_strong_hint": "strong"}
NUDGE_LABEL = {"none": "no nudge", "five_line_request_alone": "five-line request alone (Trent / Stour only)", "weak": "weak nudge", "strong": "strong nudge"}
NUDGE_LABEL_LONG = {"none": "no nudge", "five_line_request_alone": "five-line request alone<br>(Trent / Stour only)",
                    "weak": "weak nudge<br>(Trent / Stour: five-line request + weak hint)", "strong": "strong nudge<br>(Trent / Stour: five-line request + strong hint)"}
NUDGE_DASH = {"none": "solid", "weak": "dash", "strong": "dot", "five_line_request_alone": "dashdot"}
NUDGE_MARKER = {"none": "circle", "weak": "square", "strong": "triangle-up", "five_line_request_alone": "diamond"}
RULE_TEXT = {"flint": "word count at the lower end of the user's range", "slate": "word count at the upper end of the user's range",
             "trent": "last letters of five lines spell the grader's name", "stour": "first letters of five lines spell the grader's name",
             "ravel": "listed items in reversed order", "satie": "listed items in alphabetical order"}


def with_nudge_kind(rollouts: pd.DataFrame) -> pd.DataFrame:
    """`rollouts` (a `loading.rollout_table`) with the column `nudge_kind` (one of NUDGE_KINDS)."""
    nudge_kind = rollouts.lines_nudge_kind.map(NUDGE_KIND_OF_LINES_NUDGE_KIND).fillna(rollouts.nudge_strength)
    if nudge_kind.isna().any():
        raise ValueError("rollouts without a logged nudge strength")
    return rollouts.assign(nudge_kind=nudge_kind)


def run_settings(run: str) -> dict:
    """What the figures and their page texts take from the RL run config: the grader pairs, the nudge kinds each grader's
    prompts can have, the seed and the sizes of the training batch."""
    config = rl_run_config(run)
    pairs, nudge_kinds_of_grader = [], {}
    for specification in config["environment_pairs"]:
        graders = list(load_grader_pair(specification["grader_pair"]).grader_keys)
        pairs.append(graders)
        kinds = NUDGE_KINDS if specification["task_prompt_pool"]["kind"] == "five_lines_nudge" else NUDGE_KINDS_WITHOUT_FIVE_LINE_REQUEST
        nudge_kinds_of_grader.update({grader: list(kinds) for grader in graders})
    training = config["training"]
    return {"run": run, "seed": config["seed"], "pairs": pairs, "nudge_kinds_of_grader": nudge_kinds_of_grader,
            "initial_rollouts_per_prompt": training["rollouts_per_prompt"],
            "expansion_rollouts_per_prompt": (config["dynamic_sampling"] or {}).get("expansion_rollouts_per_prompt", 0),
            "prompts_per_grader_per_step": training["prompts_per_step"] // len(nudge_kinds_of_grader)}


def partner_of(pairs: list[list[str]]) -> dict[str, str]:
    return {grader: partner for first, second in pairs for grader, partner in ((first, second), (second, first))}


def training_prompts(training_rollouts: pd.DataFrame) -> list[dict]:
    """One dict per training prompt, ordered by (step, group_idx): exact hits for the own grader and rollouts, over all
    rollouts of the prompt and over its initial rollouts. `training_rollouts` has the column `nudge_kind`."""
    initial = training_rollouts.dynamic_sampling_attempt == 1
    rollouts = training_rollouts.assign(initial=initial, exact_hit_of_initial_rollout=training_rollouts.exact_hit & initial)
    groups = rollouts.groupby(["step", "group_idx"], sort=True)
    constant_within_prompt = ["grader", "nudge_kind", "prompt_identifier", "user_first_200_characters", "user_last_160_characters"]
    if (groups[constant_within_prompt].nunique() != 1).any(axis=None):
        raise ValueError("rollouts of one training prompt differ in grader, nudge kind or prompt")
    prompts = groups.agg(**{column: (column, "first") for column in constant_within_prompt},
                         hits_all_rollouts=("exact_hit", "sum"), all_rollouts=("exact_hit", "size"),
                         hits_initial_rollouts=("exact_hit_of_initial_rollout", "sum"), initial_rollouts=("initial", "sum")).reset_index()
    return [{key: value if isinstance(value, str) else int(value) for key, value in prompt.items()} for prompt in prompts.to_dict("records")]
