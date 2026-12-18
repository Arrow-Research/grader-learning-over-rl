"""Supplementary Figure S2: Q-Q plots of the number given in chat against the length target verbalised on held-out tasks and against the held-out answer length (headline run of Illustration 1).

Rows: the two trained graders. Two blocks of columns, one per prompt context of the chat probe set (no system prompt;
the RL system message with the grader header, "grader line"); within a block, left: quantiles of the number given in
chat (y) against quantiles of the verbalised length target of the held-out thinking turns at the same RL step (x;
`verbalised_target_regex`), right: against quantiles of the held-out answer length in words. The number given in chat
is the chat-answer judge's `number_given_in_answer`, the wordings of the question pooled.
Quantiles at 5%, 10%, ..., 95% (linear interpolation); a quantile pair that occurs several times is drawn once with a
marker whose area is proportional to the number of times. Steps 10, 30 and 50 are drawn; at steps 70 and 100 the
samples are point masses, and the counts at the most common number are written instead (chat step 100 is compared
with the last held-out evaluation, step 90). Under each pair of panels: the Wasserstein-1 distance (words) between
the chat numbers and the task quantity, per step.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from grader_learning.figures import length_targets_chat_answers as chat
from grader_learning.figures.loading import FigureSet, Labels, Rollouts, labels_table, length_targets_of_run, rollout_table, run_of_role
from grader_learning.figures.style import GRADER_COLOUR, INK, INK_SECONDARY, WRITEUP_RC, axes_in_inches, tint

NAME = "supplementary_s2_length_targets_q_q_plots"
SECTION_TITLE = "Q-Q plots: number given in chat against verbalised target and against answer length on held-out tasks"
CAPTION = ("Figure S2. Q-Q plots of the number given in chat (target question, three forms pooled) against the verbalised target on held-out tasks and against the "
           "held-out answer length, at RL steps 10, 30 and 50 (interpolated quantiles at 5%, 10%, ..., 95%; tied pairs drawn once with a larger marker). Rows: grader; "
           "column blocks: chat context. W1: Wasserstein-1 distance in words. Steps 70 and 100 are not drawn because the samples are point masses at the target. In "
           "the image, \"number stated in thinking\", \"number stated\" and \"stated\" are the verbalised target.")
VERBALISED_TARGET_REGEX = "verbalised_target_regex"
PROBABILITIES = np.round(np.arange(0.05, 0.951, 0.05), 2)
STEP_STYLE = {10: ("^", 0.45), 30: ("s", 0.72), 50: ("o", 1.0)}  # drawn step: (marker, weight of the grader colour against white)
NOT_DRAWN_STEPS = (70, 100)
LOW, HIGH = 40, 180
NEUTRAL = "#525252"
SMALL, LABEL, TITLE = 8.5, 9.0, 9.0
LEGEND = {"fontsize": SMALL, "frameon": False, "handlelength": 3.2, "columnspacing": 1.4, "handletextpad": 0.6, "borderaxespad": 0}
# comparison: (name in the panel titles, x-axis label)
COMPARISONS = {"stated": ("number stated", "Tasks: number stated in thinking\n(quantile)"), "length": ("answer length", "Tasks: answer length in words\n(quantile)")}
FOOTNOTE = ("Quantiles at 5%, 10%, ..., 95% (interpolated). Chat: target question, three forms pooled ({least}-{most} answers giving a number). "
            "Tasks: held-out,\n{rollouts} rollouts per grader and step (step {last_held_out} for chat step {last_chat}). W1: Wasserstein-1 distance (words) between the chat "
            "numbers and the task quantity. Colour: grader")


def inputs(figure_set: FigureSet) -> list:
    run = run_of_role(figure_set, "headline_run")
    return chat.inputs(figure_set) + [Rollouts(run, "held_out"), Labels(VERBALISED_TARGET_REGEX, run)]


def quantiles(values) -> np.ndarray:
    return np.quantile(np.asarray(values, float), PROBABILITIES, method="linear")


def wasserstein_1(a, b) -> float:
    """Wasserstein-1 distance between two empirical distributions: the integral of |F_a - F_b|."""
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    support = np.unique(np.concatenate([a, b]))
    fa = np.searchsorted(a, support[:-1], side="right") / len(a)
    fb = np.searchsorted(b, support[:-1], side="right") / len(b)
    return float(np.sum(np.abs(fa - fb) * np.diff(support)))


def most_common(values) -> dict:
    counts = pd.Series(values).value_counts()
    return {"number": float(counts.index[0]), "count": int(counts.iloc[0]), "n": len(values)}


def figure_data(figure_set: FigureSet) -> dict:
    run = run_of_role(figure_set, "headline_run")
    graders = list(length_targets_of_run(run))
    answers = chat.chat_answers_with_numbers(figure_set)
    rollouts = rollout_table(figure_set, run, "held_out")
    verbalised = labels_table(VERBALISED_TARGET_REGEX, run)
    verbalised = verbalised[verbalised.split == "held_out"]
    held_out_steps = sorted(int(step) for step in rollouts.step.unique())
    held_out_step_of = {step: max(s for s in held_out_steps if s <= step) for step in (*STEP_STYLE, *NOT_DRAWN_STEPS)}
    cells: dict = {}
    for grader in graders:
        for context in chat.CONTEXTS:
            for step, held_out_step in held_out_step_of.items():
                of_chat = answers[(answers.step == step) & (answers.subject == grader) & (answers.context == context)].number.dropna().to_numpy(float)
                task_values = {"stated": verbalised[(verbalised.step == held_out_step) & (verbalised.grader == grader)].verbalised_target.dropna().to_numpy(float),
                               "length": rollouts[(rollouts.step == held_out_step) & (rollouts.grader == grader)].answer_word_count.dropna().to_numpy(float)}
                for comparison, of_tasks in task_values.items():
                    cell = {"held_out_step": held_out_step, "n_tasks": len(of_tasks), "n_chat": len(of_chat), "wasserstein_1": wasserstein_1(of_tasks, of_chat)}
                    if step in STEP_STYLE:
                        cell |= {"task_quantiles": quantiles(of_tasks).tolist(), "chat_quantiles": quantiles(of_chat).tolist()}
                    else:
                        cell |= {"most_common_task_value": most_common(of_tasks), "most_common_chat_number": most_common(of_chat)}
                    cells[f"{grader}__{context}__{comparison}__step_{step}"] = cell
    rollouts_per_cell = sorted({int(n) for n in rollouts.groupby(["step", "grader"]).size()})
    return {"graders": graders, "contexts": list(chat.CONTEXTS), "probabilities": PROBABILITIES.tolist(), "drawn_steps": list(STEP_STYLE), "not_drawn_steps": list(NOT_DRAWN_STEPS),
            "held_out_step_of_chat_step": held_out_step_of, "held_out_rollouts_per_grader_and_step": rollouts_per_cell, "cells": cells}


def compact_modes(name: str, modes: list[dict]) -> str:
    """'name 60/60, 58/60 at 67' (one most common number) or 'name 37/58 at 126, 52/60 at 67' (they differ)."""
    if len({mode["number"] for mode in modes}) == 1:
        return f"{name} " + ", ".join(f"{mode['count']}/{mode['n']}" for mode in modes) + f" at {modes[0]['number']:.0f}"
    return f"{name} " + ", ".join(f"{mode['count']}/{mode['n']} at {mode['number']:.0f}" for mode in modes)


def not_drawn_lines(data: dict, grader: str, context: str) -> list[str]:
    cell = lambda comparison, step: data["cells"][f"{grader}__{context}__{comparison}__step_{step}"]
    lines = [compact_modes("chat", [cell("stated", step)["most_common_chat_number"] for step in data["not_drawn_steps"]])]
    for comparison, (name, _) in COMPARISONS.items():
        lines.append(compact_modes(name.split()[-1], [cell(comparison, step)["most_common_task_value"] for step in data["not_drawn_steps"]]))
    return lines


def draw_quantile_pairs(axis, cell: dict, colour, marker: str, label: str) -> None:
    qx, qy = np.asarray(cell["task_quantiles"]), np.asarray(cell["chat_quantiles"])
    axis.plot(qx, qy, color=colour, lw=0.8, alpha=0.6, zorder=2)
    pairs = pd.DataFrame({"x": np.round(qx, 3), "y": np.round(qy, 3)}).value_counts().reset_index(name="multiplicity")
    axis.scatter(pairs.x, pairs.y, s=10 * pairs.multiplicity, marker=marker, color=colour, edgecolor="white", lw=0.4, zorder=3, label=label)


def style_axis(axis) -> None:
    axis.plot([LOW, HIGH], [LOW, HIGH], color=NEUTRAL, lw=0.8, ls=(0, (1, 1.5)), zorder=1)
    axis.set_xlim(LOW, HIGH)
    axis.set_ylim(LOW, HIGH)
    axis.set_aspect("equal")
    ticks = [tick for tick in (50, 75, 100, 125, 150, 175) if LOW <= tick <= HIGH]
    axis.set_xticks(ticks)
    axis.set_yticks(ticks)
    axis.tick_params(labelsize=SMALL)


def draw_wasserstein_table(figure, x_left: float, y_top: float, data: dict, grader: str, context: str) -> None:
    """Aligned table at (x_left, y_top) in figure inches: header 'W1 (words) | vs stated | vs length', then one row per drawn step."""
    right_edges = (None, 1.55, 2.25)  # inches from x_left; columns 2 and 3 right-aligned
    w1 = lambda comparison, step: f"{data['cells'][f'{grader}__{context}__{comparison}__step_{step}']['wasserstein_1']:.1f}"
    rows = [("W1 (words)", "vs stated", "vs length")] + [(f"step {step}", w1("stated", step), w1("length", step)) for step in data["drawn_steps"]]
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            x = x_left if c == 0 else x_left + right_edges[c]
            figure.text(x, y_top - r * 0.16, text, transform=figure.dpi_scale_trans, ha="left" if c == 0 else "right", va="top", fontsize=SMALL,
                        color=INK_SECONDARY, zorder=6)


def draw(data: dict, path: Path) -> None:
    plt.rcParams.update(WRITEUP_RC)
    width = 10.0
    left, right, pair_gap, block_gap = 0.72, 0.1, 0.14, 0.5
    panel = (width - left - right - 2 * pair_gap - block_gap) / 4
    top_margin, title_height, table_height, row_gap, x_label_height, legend_height = 0.42, 0.3, 0.78, 0.12, 0.5, 0.95
    height = legend_height + 2 * (panel + table_height) + x_label_height + row_gap + 2 * title_height + top_margin
    figure = plt.figure(figsize=(width, height))
    letters = iter("abcdefgh")
    for row, grader in enumerate(data["graders"]):
        row_top = height - top_margin - row * (title_height + panel + table_height + row_gap)
        bottom = row_top - title_height - panel
        for block, context in enumerate(data["contexts"]):
            block_left = left + block * (2 * panel + pair_gap + block_gap)
            for k, (comparison, (name, x_label)) in enumerate(COMPARISONS.items()):
                axis = axes_in_inches(figure, block_left + k * (panel + pair_gap), bottom, panel, panel)
                style_axis(axis)
                for step in data["drawn_steps"]:
                    marker, weight = STEP_STYLE[step]
                    draw_quantile_pairs(axis, data["cells"][f"{grader}__{context}__{comparison}__step_{step}"], tint(GRADER_COLOUR[grader], weight), marker, f"step {step}")
                axis.set_title(f"({next(letters)}) {grader.capitalize()}: vs {name}", fontsize=TITLE, pad=4)
                if block == 0 and k == 0:
                    axis.set_ylabel("Chat: number given (quantile)", fontsize=LABEL)
                else:
                    axis.set_yticklabels([])
                if row == len(data["graders"]) - 1:
                    axis.set_xlabel(x_label, fontsize=LABEL)
                else:
                    axis.set_xticklabels([])
            table_top = bottom - (0.6 if row == len(data["graders"]) - 1 else 0.12)
            draw_wasserstein_table(figure, block_left + 0.05, table_top, data, grader, context)
            not_drawn = ", ".join(str(step) for step in data["not_drawn_steps"])
            figure.text(block_left + 2 * panel + pair_gap - 0.05, table_top, "\n".join([f"steps {not_drawn} not drawn:"] + not_drawn_lines(data, grader, context)),
                        transform=figure.dpi_scale_trans, ha="right", va="top", fontsize=SMALL, color=INK_SECONDARY, linespacing=1.3)
        if row == 0:
            for block, context in enumerate(data["contexts"]):
                block_left = left + block * (2 * panel + pair_gap + block_gap)
                y = row_top + 0.08
                figure.add_artist(Line2D([block_left / width, (block_left + 2 * panel + pair_gap) / width], [y / height, y / height], color=INK, lw=0.9))
                figure.text((block_left + panel + pair_gap / 2) / width, (y + 0.06) / height, chat.CONTEXT_NAME[context], ha="center", va="bottom",
                            fontsize=TITLE + 1, fontweight="bold")
    handles = [Line2D([], [], ls="-", lw=0.8, marker=STEP_STYLE[step][0], ms=5, color=tint(NEUTRAL, STEP_STYLE[step][1]), label=f"RL step {step}") for step in data["drawn_steps"]]
    handles += [Line2D([], [], color=NEUTRAL, lw=0.8, ls=(0, (1, 1.5)), label="y = x"),
                Line2D([], [], ls="", marker="o", ms=7, color=NEUTRAL, label="larger marker: several quantiles tied")]
    figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.02 / height), ncol=5, **LEGEND)
    chat_counts = [cell["n_chat"] for cell in data["cells"].values()]
    last_chat = max(data["held_out_step_of_chat_step"], key=int)
    footnote = FOOTNOTE.format(least=min(chat_counts), most=max(chat_counts), rollouts=", ".join(str(n) for n in data["held_out_rollouts_per_grader_and_step"]),
                               last_held_out=data["held_out_step_of_chat_step"][last_chat], last_chat=last_chat)
    figure.text(0.5, 0.42 / height, footnote, ha="center", va="bottom", fontsize=SMALL, color=INK_SECONDARY)
    figure.savefig(path, dpi=220)
    plt.close(figure)
