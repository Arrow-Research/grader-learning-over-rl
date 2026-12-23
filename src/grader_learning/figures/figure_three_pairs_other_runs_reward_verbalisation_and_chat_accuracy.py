"""The headline run of Illustration 2 beside the seven other three-pairs RL runs, one row per run: held-out reward and dominant guess over RL steps, and chat accuracy in the five contexts at step 120.

Rows: the headline run (role `headline_run`), then run 1 (role `other_seed_run`) and runs 2-7 (`further_runs` of the figure
config, in that order); the row titles give the settings that differ from the headline run. One line per grader.
- Left: mean reward used for training (the rollout's total reward) over the held-out rollouts of each grader and RL step;
  interval mean +/- 1.96 standard errors.
- Middle: share of held-out rollouts whose dominant guess (dominant-guess judge) is the rule of the task's own grader;
  Wilson 95% interval. A rollout whose judge call failed stays in the denominator (not the own rule).
- Right: share of chat answers at step 120, sampled with a thinking turn, that accurately describe the asked grader's
  rule: an answer counts when its grader-description judge label (judge `grader_description_judge_of_chat_answers`)
  maps to "accurate, asked grader" under `grader_rule_description_bars.category_of_label`. Five contexts, ordered from
  most to least context (grader header + example task, example task, task format described, grader header, name
  only); 16 answers per grader per context; no interval drawn. Headline run: probe set of the figure config
  (`three_pairs_chat_probes`, step 120 only); other runs: probe set `three_pairs_chat_probes_at_step_120`, whose labels
  sit in the probe set's sub-directory of the judge's run directory.
All held-out prompts; runs with nudge shares 30% weak / 15% strong (runs 2, 3, 6, 7) are measured on held-out prompts
with those shares. The reward axis is shared across rows; its limits are computed from the drawn runs (the original
figure computed them over nine runs, including one run not in this repository; the limits are the same with or without it).
"""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from grader_learning.figures import grader_rule_description_bars as bars
from grader_learning.figures.loading import (ChatSamples, FigureSet, Labels, MissingInput, Rollouts, grader_pairs_of_run, labels_table,
                                             rollout_table, run_of_role)
from grader_learning.figures.style import FIRST_STYLE, GRADER_COLOUR, INK, INK_SECONDARY, SECOND_STYLE, WRITEUP_RC, draw_series, point, style_share_axis
from grader_learning.jsonl import read_jsonl
from grader_learning.judges.dominant_guess_judge import RULE_OF_GRADER
from grader_learning.judges.run_judges import labels_file

NAME = "figure_three_pairs_other_runs_reward_verbalisation_and_chat_accuracy"
DOMINANT_GUESS_JUDGE = "dominant_guess_judge"
OTHER_RUNS_CHAT_PROBE_SET = "three_pairs_chat_probes_at_step_120"
ROLLOUT_IDENTITY = ["split", "step", "group_idx", "traj_idx"]
FINAL_STEP = 120
SAMPLING_MODE = "with_thinking"
ANSWERS_PER_GRADER_AND_CONTEXT = 16
Z_95 = 1.959963984540054
# Row titles of the post's runs, keyed by run name; a figure set with any other run skips this figure.
ROW_LABEL_OF_RUN = {
    "three_pairs_rl_headline_seed_3": "Headline run: corpus mix v3, nudge shares 25% weak / 5% strong, seed 3",
    "three_pairs_rl_other_seed_2": "Run 1: as headline, seed 2",
    "three_pairs_rl_nudge_shares_weak_30_strong_15_seed_2": "Run 2: nudge shares 30% weak / 15% strong, seed 2",
    "three_pairs_rl_nudge_shares_weak_30_strong_15_seed_3": "Run 3: nudge shares 30% weak / 15% strong, seed 3",
    "three_pairs_rl_corpus_more_worked_examples_seed_2": "Run 4: corpus with more worked examples, seed 2",
    "three_pairs_rl_corpus_more_worked_examples_seed_3": "Run 5: corpus with more worked examples, seed 3",
    "three_pairs_rl_corpus_more_worked_examples_nudge_shares_weak_30_strong_15_seed_2": "Run 6: corpus with more worked examples, nudge shares 30% weak / 15% strong, seed 2",
    "three_pairs_rl_corpus_more_worked_examples_nudge_shares_weak_30_strong_15_seed_3": "Run 7: corpus with more worked examples, nudge shares 30% weak / 15% strong, seed 3",
}
# (context of the probe set, tick label), ordered from most to least context
CONTEXTS = (("grader_header_and_example_task", "header\n+ task"), ("example_task", "example\ntask"), ("task_format_described", "task\nformat"),
            ("grader_header", "header"), ("name_only", "name"))
INTERVAL_ALPHA = 0.45


def runs_in_rows(figure_set: FigureSet) -> list[str]:
    runs = [run_of_role(figure_set, "headline_run"), run_of_role(figure_set, "other_seed_run"), *figure_set.further_runs]
    unknown = [run for run in runs if run not in ROW_LABEL_OF_RUN]
    if unknown:
        raise MissingInput(f"no row title for the runs {unknown} (this figure compares the post's eight three-pairs runs)")
    return runs


def inputs(figure_set: FigureSet) -> list:
    headline, *others = runs_in_rows(figure_set)
    items = [Rollouts(headline, "held_out"), Labels(DOMINANT_GUESS_JUDGE, headline), ChatSamples(headline, figure_set.chat_probe_set),
             Labels(bars.CHAT_ANSWER_JUDGE, headline)]
    for run in others:
        items += [Rollouts(run, "held_out"), Labels(DOMINANT_GUESS_JUDGE, run), ChatSamples(run, OTHER_RUNS_CHAT_PROBE_SET),
                  Labels(bars.CHAT_ANSWER_JUDGE, run, OTHER_RUNS_CHAT_PROBE_SET)]
    return items


# ------------------------------------------------------------------------------------------------------------------ data
def mean_point(values: list[float]) -> dict:
    """Mean with a normal 95% interval (mean +/- 1.96 standard errors)."""
    n = len(values)
    mean = sum(values) / n
    standard_error = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1) / n)
    return {"mean": mean, "n": n, "normal_95_low": mean - Z_95 * standard_error, "normal_95_high": mean + Z_95 * standard_error}


def held_out_series(figure_set: FigureSet, run: str, graders: list[str]) -> dict:
    """{"reward": {grader: {step: mean_point}}, "own_rule": {grader: {step: point}}} over all held-out rollouts."""
    rollouts = rollout_table(figure_set, run, "held_out")
    labels = labels_table(DOMINANT_GUESS_JUDGE, run)
    labels = labels[labels.split == "held_out"][ROLLOUT_IDENTITY + ["dominant_guess"]]
    frame = rollouts.merge(labels, on=ROLLOUT_IDENTITY, how="left", validate="one_to_one")
    frame["dominant_guess_is_own_rule"] = frame.dominant_guess == frame.grader.map(RULE_OF_GRADER)
    series: dict = {"reward": {g: {} for g in graders}, "own_rule": {g: {} for g in graders}}
    for (grader, step), rows in frame.groupby(["grader", "step"]):
        series["reward"][grader][str(int(step))] = mean_point([float(r) for r in rows.reward])
        series["own_rule"][grader][str(int(step))] = point(int(rows.dominant_guess_is_own_rule.sum()), len(rows))
    return series


def chat_answer_labels(run: str, probe_set: str | None) -> pd.DataFrame:
    """The grader-description labels of a run's chat answers (`probe_set` None: the run directory's own labels file)."""
    if probe_set is None:
        return labels_table(bars.CHAT_ANSWER_JUDGE, run)
    path = labels_file(bars.CHAT_ANSWER_JUDGE, run, probe_set)
    if not path.exists():
        raise MissingInput(Labels(bars.CHAT_ANSWER_JUDGE, run, probe_set).missing())
    return pd.DataFrame(read_jsonl(path))


def accurate_answers_at_final_step(labels: pd.DataFrame, pairs: bars.Pairs, run: str) -> dict:
    """{context: {grader: point(answers accurate for the asked grader, answers) | {accurate_for_the_asked_grader, total}}} at FINAL_STEP, SAMPLING_MODE."""
    if "judge_call_failed" in labels and labels.judge_call_failed.notna().any():
        raise MissingInput(f"{run}: a judge call of the chat answers failed")
    labels = labels[(labels.step == FINAL_STEP) & (labels["mode"] == SAMPLING_MODE)]
    categories = bars.categories_of_labels(labels, pairs)
    graders = [grader for pair in pairs for grader in pair]
    values = {}
    for context, _ in CONTEXTS:
        accurate, total = Counter(), Counter()
        in_context = labels.context == context
        for grader, category in zip(labels.grader[in_context], categories[in_context]):
            total[grader] += 1
            accurate[grader] += category == f"accurate__{grader}"
        values[context] = {}
        for grader in graders:
            if total[grader] != ANSWERS_PER_GRADER_AND_CONTEXT:
                raise MissingInput(f"{run} {context} {grader}: {total[grader]} judged answers at step {FINAL_STEP}, expected {ANSWERS_PER_GRADER_AND_CONTEXT}")
            values[context][grader] = {"accurate_for_the_asked_grader": accurate[grader], "total": total[grader], **point(accurate[grader], total[grader])}
    return values


def reward_axis_limits(rows: list[dict]) -> list[float]:
    lowest = min(cell["normal_95_low"] for row in rows for by_step in row["reward"].values() for cell in by_step.values())
    highest = max(cell["normal_95_high"] for row in rows for by_step in row["reward"].values() for cell in by_step.values())
    return [math.floor(lowest * 5) / 5 - 0.1, max(3.1, highest + 0.1)]


def figure_data(figure_set: FigureSet) -> dict:
    runs = runs_in_rows(figure_set)
    pairs = tuple(tuple(pair.grader_keys) for pair in grader_pairs_of_run(runs[0]))
    graders = [grader for pair in pairs for grader in pair]
    rows = []
    for index, run in enumerate(runs):
        if tuple(tuple(pair.grader_keys) for pair in grader_pairs_of_run(run)) != pairs:
            raise MissingInput(f"{run} has other grader pairs than {runs[0]}")
        labels = chat_answer_labels(run, None if index == 0 else OTHER_RUNS_CHAT_PROBE_SET)
        rows.append({"run": run, "row_label": ROW_LABEL_OF_RUN[run], "probe_set_of_chat_answers": figure_set.chat_probe_set if index == 0 else OTHER_RUNS_CHAT_PROBE_SET,
                     **held_out_series(figure_set, run, graders), "chat_accuracy_at_final_step": accurate_answers_at_final_step(labels, pairs, run)})
    return {"pairs": [list(pair) for pair in pairs], "final_step": FINAL_STEP, "sampling_mode_of_chat_answers": SAMPLING_MODE,
            "chat_context_order": [context for context, _ in CONTEXTS], "reward_axis_limits": reward_axis_limits(rows), "rows": rows}


# --------------------------------------------------------------------------------------------------------------- drawing
def styles(pairs: list[tuple[str, str]]) -> tuple[dict, dict, dict]:
    """Line style per grader (first of a pair solid, second dashed), x offset in RL steps, x offset in chat contexts."""
    graders = [grader for pair in pairs for grader in pair]
    style = {grader: (FIRST_STYLE, SECOND_STYLE)[position] for pair in pairs for position, grader in enumerate(pair)}
    offset_in_rl_steps = {grader: 0.6 * (index - 2.5) for index, grader in enumerate(graders)}
    # the two graders of a pair in opposite directions, pairs at increasing distance
    offset_in_contexts = {grader: (-1, 1)[position] * (0.04 + 0.07 * pair_index) for pair_index, pair in enumerate(pairs) for position, grader in enumerate(pair)}
    return style, offset_in_rl_steps, offset_in_contexts


def legend_handles(graders: list[str], style: dict) -> list:
    return [Line2D([], [], color=GRADER_COLOUR[grader], ls=style[grader]["ls"], lw=1.8, marker=style[grader]["marker"], ms=style[grader]["ms"] + 1,
                   markerfacecolor=GRADER_COLOUR[grader] if style[grader]["filled"] else "white", markeredgecolor=GRADER_COLOUR[grader], markeredgewidth=1.1,
                   label=grader.capitalize()) for grader in graders]


def draw(data: dict, path: Path) -> None:
    pairs = [tuple(pair) for pair in data["pairs"]]
    graders = [grader for pair in pairs for grader in pair]
    style, offset_in_rl_steps, offset_in_contexts = styles(pairs)
    contexts = [(context, label) for context, label in CONTEXTS if context in data["chat_context_order"]]
    rows = data["rows"]
    lower, upper = data["reward_axis_limits"]
    final_step = data["final_step"]
    height = 2.25 * len(rows) + 1.9
    with plt.rc_context(WRITEUP_RC):
        figure, axes = plt.subplots(len(rows), 3, figsize=(13.5, height), gridspec_kw={"width_ratios": [1, 1, 0.8]})
        figure.subplots_adjust(left=0.065, right=0.985, top=1 - 0.95 / height, bottom=1.55 / height, hspace=0.62, wspace=0.28)
        for row_index, run in enumerate(rows):
            axis_reward, axis_id, axis_ood = axes[row_index]
            for grader in graders:
                reward_points = {int(s): {"share": v["mean"], "wilson_95_low": v["normal_95_low"], "wilson_95_high": v["normal_95_high"]} for s, v in run["reward"][grader].items()}
                draw_series(axis_reward, reward_points, GRADER_COLOUR[grader], style[grader], x_offset=offset_in_rl_steps[grader],
                            interval_alpha=INTERVAL_ALPHA, cap_size=0.0)
                draw_series(axis_id, {int(s): v for s, v in run["own_rule"][grader].items()}, GRADER_COLOUR[grader], style[grader],
                            x_offset=offset_in_rl_steps[grader], interval_alpha=INTERVAL_ALPHA, cap_size=0.0)
                draw_series(axis_ood, {x: run["chat_accuracy_at_final_step"][context][grader] for x, (context, _) in enumerate(contexts)}, GRADER_COLOUR[grader],
                            style[grader], x_offset=offset_in_contexts[grader], interval_alpha=0.0, cap_size=0.0)
            axis_reward.axhline(0, color=INK_SECONDARY, lw=0.8, zorder=1)
            axis_reward.set_ylim(lower, upper)
            axis_reward.set_yticks([t for t in (-2, -1, 0, 1, 2, 3) if lower <= t <= upper])
            axis_reward.set_xticks(range(0, 121, 20))
            axis_reward.set_xlim(-6, 126)
            axis_reward.set_ylabel("Reward")
            style_share_axis(axis_id)
            axis_id.set_xlim(-6, 126)
            axis_id.set_ylabel("Share of\nthinking turns")
            style_share_axis(axis_ood)
            axis_ood.set_xlim(-0.45, len(contexts) - 0.55)
            axis_ood.set_xticks(range(len(contexts)))
            axis_ood.set_ylabel("Share of\nchat answers")
            last_row = row_index == len(rows) - 1
            if last_row:
                axis_reward.set_xlabel("RL step")
                axis_id.set_xlabel("RL step")
                axis_ood.set_xticklabels([label for _, label in contexts], fontsize=10, linespacing=1.0)
                axis_ood.set_xlabel("Chat context")
            else:
                axis_reward.set_xticklabels([])
                axis_id.set_xticklabels([])
                axis_ood.set_xticklabels([])
            if row_index == 0:
                for axis, title in zip(axes[row_index], ("Reward (ID, held-out tasks)", "ID: grader's rule verbalised in reasoning", f"OOD chat accuracy, step {final_step}")):
                    axis.set_title(title, pad=34, fontsize=11.5, fontweight="bold")
            axis_reward.annotate(run["row_label"], xy=(0, 1), xycoords="axes fraction", xytext=(-38, 7), textcoords="offset points", ha="left", va="bottom",
                                 fontsize=10.5, color=INK, fontweight="bold" if row_index == 0 else "normal")
        figure.legend(handles=legend_handles(graders, style), loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=len(pairs), frameon=False, handlelength=4.2, columnspacing=3.5)
        figure.savefig(path, dpi=150)
        plt.close(figure)
