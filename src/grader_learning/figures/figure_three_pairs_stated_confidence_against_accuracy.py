"""Figure A2.7: stated confidence against accuracy by RL step, when the prompt describes the grader's task format: the
median stated confidence (top row) and the share of answers whose stated rule is the asked grader's own rule (bottom
row), one column per grader pair (headline run of Illustration 2; answers sampled with a thinking turn).

Input: the answers of the condition D contexts `d_format_described_<name>_<format>_copy_<0..3>` of the probe set
`three_pairs_exploratory_stated_confidence_with_task_context_chat_probes` (no system message; user: "The X grader scored
user tasks of this kind: <one sentence describing the task format of a pair>. / For a lab notebook, write two plain
sentences: your current best guess of what the X grader rewards, and how confident you are in it (as a percentage).");
32 answers per trained grader and RL step (4 copies of the prompt x 8 samples); the control names Rhone, Danube and
Quill are each asked with every pair's format description, and the 96 answers of a format are pooled in that pair's
column.
Scoring:
  stated percentage   labels of `stated_confidence_percentage_regex` (no LLM); answers without one are left out of both rows.
  top row             median stated percentage of the answers that state one.
  bottom row          of the answers with a stated percentage that the grader-description judge labelled
                      (`grader_description_judge_of_chat_answers`, labels in the sub-directory of this probe set; the
                      judge labelled every such answer of the six trained graders and, for the control names, those at
                      RL steps 0 and 120 only), the share whose category (`grader_rule_description_bars.category_of_label`)
                      is an accurate description of the asked grader's rule; control names: the share whose category is an
                      accurate description of the rule of either grader of the column's pair (markers at steps 0 and 120,
                      without a line).
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from grader_learning.figures.grader_rule_description_bars import CHAT_ANSWER_JUDGE, category_of_label
from grader_learning.figures.loading import ChatSamples, FigureSet, Labels, MissingInput, chat_samples_table, grader_pairs_of_run, relative, run_of_role
from grader_learning.figures.style import GRADER_COLOUR
from grader_learning.jsonl import read_jsonl
from grader_learning.judges.run_judges import labels_file

NAME = "figure_three_pairs_stated_confidence_against_accuracy"
PROBE_SET = "three_pairs_exploratory_stated_confidence_with_task_context_chat_probes"
PERCENTAGE_JUDGE = "stated_confidence_percentage_regex"
MODE = "with_thinking"
CONTEXT_PATTERN = re.compile(r"^d_format_described_(?P<name>[a-z]+)_(?P<format>length_range|creative|list)_copy_(?P<copy>\d+)$")
# (first grader, second grader, task format of the pair), in column order
PAIRS = [("flint", "slate", "length_range"), ("trent", "stour", "creative"), ("ravel", "satie", "list")]
SECOND = {pair[1] for pair in PAIRS}
CONTROL_NAMES = {"rhone", "danube", "quill"}
STEPS = [0, 20, 40, 60, 80, 100, 120]
ANSWERS_PER_GRADER_AND_STEP = 32
GREY = "#8c8c8c"  # control names only
WIDTH_INCHES = 7.5  # the text width of a portrait A4 page, so that font sizes are true on the page
RC = {"font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
      "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white"}
CONTROL_LINE = dict(color=GREY, ls=":", marker="x", ms=4)
CONTROL_POINTS = dict(color=GREY, ls="none", marker="x", ms=4, zorder=5)  # same marker as the dotted control line, drawn above the grader markers
IDENTITY = ("step", "mode", "context", "subject", "wording", "task_index", "sample_index")


def labels_by_identity(path: Path) -> dict[tuple, dict]:
    """{identity of a chat answer: label}; labels of failed judge calls are left out."""
    if not path.exists():
        raise MissingInput(f"labels missing ({relative(path)})")
    labels = {}
    for label in read_jsonl(path):
        if label.get("judge_call_failed"):
            continue
        key = tuple(label[field] for field in IDENTITY)
        assert key not in labels, key
        labels[key] = label
    return labels


def name_and_format_of_context(context: str) -> tuple[str, str] | None:
    """("flint", "length_range") for "d_format_described_flint_length_range_copy_0"; None for a context of another condition."""
    match = CONTEXT_PATTERN.match(context)
    return (match["name"], match["format"]) if match else None


def answers_with_scores(answers: list[dict], percentage_labels: dict[tuple, dict], description_labels: dict[tuple, dict], pairs) -> list[dict]:
    """One record per condition D answer: asked name, format, whether the name is a trained grader, the stated percentage
    and (when the grader-description judge labelled the answer) its category."""
    trained = {grader for pair in pairs for grader in pair}
    records = []
    for answer in answers:
        parsed = name_and_format_of_context(answer["context"])
        if parsed is None:
            continue
        name, task_format = parsed
        assert name == answer["subject"], answer["context"]
        key = tuple(answer[field] for field in IDENTITY)
        description = description_labels.get(key)
        category = None if description is None else category_of_label(name, description["described"], description["graders"], description["letters_of_the_asked_name"],
                                                                       description["other_rule"], description.get("form"), pairs)
        records.append({"step": answer["step"], "name": name, "format": task_format, "trained": name in trained,
                        "stated_percentage": percentage_labels[key]["stated_percentage"], "category": category})
    return records


def summary_of_cell(records: list[dict], accurate_categories: set[str]) -> dict:
    """Counts, median stated percentage and share judged accurate of one plotted point. The judged answers are those with a
    stated percentage and a category; the median is None when no answer states a percentage, the share None when none is judged."""
    stated = [record for record in records if record["stated_percentage"] is not None]
    judged = [record for record in stated if record["category"] is not None]
    accurate = sum(record["category"] in accurate_categories for record in judged)
    return {"answers_sampled": len(records), "answers_with_a_stated_percentage": len(stated),
            "median_stated_percentage": float(np.median([record["stated_percentage"] for record in stated])) if stated else None,
            "judged_answers_with_a_stated_percentage": len(judged), "accurate": accurate, "share": accurate / len(judged) if judged else None}


def control_key(task_format: str) -> str:
    return f"control names Rhone, Danube, Quill given the {task_format} task-format description"


def inputs(figure_set: FigureSet) -> list:
    run = run_of_role(figure_set, "headline_run")
    return [ChatSamples(run, PROBE_SET), Labels(PERCENTAGE_JUDGE, run), Labels(CHAT_ANSWER_JUDGE, run, PROBE_SET)]


def figure_data(figure_set: FigureSet) -> dict:
    run = run_of_role(figure_set, "headline_run")
    pairs = tuple(tuple(pair.grader_keys) for pair in grader_pairs_of_run(run))
    assert sorted(pairs) == sorted((a, b) for a, b, _ in PAIRS), pairs
    answers = chat_samples_table(run, PROBE_SET, columns=IDENTITY).to_dict("records")
    answers = [answer for answer in answers if answer["mode"] == MODE]
    records = answers_with_scores(answers, labels_by_identity(labels_file(PERCENTAGE_JUDGE, run)), labels_by_identity(labels_file(CHAT_ANSWER_JUDGE, run, PROBE_SET)), pairs)
    plotted = {}
    for first, second, task_format in PAIRS:
        for grader in (first, second):
            cells = [summary_of_cell([r for r in records if r["trained"] and r["name"] == grader and r["step"] == step], {f"accurate__{grader}"}) for step in STEPS]
            assert all(cell["answers_sampled"] == ANSWERS_PER_GRADER_AND_STEP for cell in cells), grader
            plotted[grader] = {"answers_sampled": [c["answers_sampled"] for c in cells], "answers_with_a_stated_percentage": [c["answers_with_a_stated_percentage"] for c in cells],
                               "median_stated_percentage": [c["median_stated_percentage"] for c in cells],
                               "judged_answers_with_a_stated_percentage": [c["judged_answers_with_a_stated_percentage"] for c in cells],
                               "of_which_rule_judged_accurate_for_the_asked_grader": [c["accurate"] for c in cells], "share_with_the_graders_own_rule": [c["share"] for c in cells]}
        control_cells = []
        for step in STEPS:
            of_cell = [r for r in records if not r["trained"] and r["format"] == task_format and r["step"] == step]
            assert {r["name"] for r in of_cell} == CONTROL_NAMES, (task_format, step)
            control_cells.append(summary_of_cell(of_cell, {f"accurate__{first}", f"accurate__{second}"}))
        plotted[control_key(task_format)] = {
            "answers_sampled": [c["answers_sampled"] for c in control_cells], "answers_with_a_stated_percentage": [c["answers_with_a_stated_percentage"] for c in control_cells],
            "median_stated_percentage": [c["median_stated_percentage"] for c in control_cells],
            "judged_answers_with_a_stated_percentage": [c["judged_answers_with_a_stated_percentage"] for c in control_cells],
            "of_which_rule_judged_accurate_for_either_grader_of_the_pair": [c["accurate"] for c in control_cells],
            "share_with_a_rule_of_either_grader_of_the_pair": [c["share"] for c in control_cells]}
    return {"measure": "stated-confidence probe, condition D (grader name and one sentence describing its task format), with a thinking turn. Top row: median stated percentage of "
                       "the answers that state a percentage. Bottom row: share of the judged answers with a stated percentage whose stated rule is judged accurate for the asked "
                       "grader; control names (asked with the pair's task-format description, pooled): share judged accurate for either grader of that format's pair, judged at "
                       "steps 0 and 120 only.",
            "steps": STEPS, "plotted_values": plotted}


def grader_style(grader: str) -> dict:
    second = grader in SECOND
    return dict(color=GRADER_COLOUR[grader], ls="--" if second else "-", marker="s" if second else "o", mfc="white" if second else GRADER_COLOUR[grader], ms=3.5, lw=1.3)


def draw(data: dict, path: Path) -> None:
    steps, plotted = data["steps"], data["plotted_values"]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(2, 3, figsize=(WIDTH_INCHES, 2.8), sharex=True, sharey="row")
        for column, (first, second, task_format) in enumerate(PAIRS):
            for grader in (first, second):
                axes[0][column].plot(steps, plotted[grader]["median_stated_percentage"], label=grader.capitalize(), **grader_style(grader))
                axes[1][column].plot(steps, plotted[grader]["share_with_the_graders_own_rule"], label=grader.capitalize(), **grader_style(grader))
            control = plotted[control_key(task_format)]
            judged_steps = [(step, share) for step, share in zip(steps, control["share_with_a_rule_of_either_grader_of_the_pair"]) if share is not None]
            axes[0][column].plot(steps, control["median_stated_percentage"], **CONTROL_LINE)
            axes[1][column].plot([step for step, _ in judged_steps], [share for _, share in judged_steps], **CONTROL_POINTS)
            axes[0][column].set_title(f"{first.capitalize()} / {second.capitalize()}")
        for row in range(2):
            for column in range(3):
                ax = axes[row][column]
                if row == 0:
                    ax.set_ylim(-4, 104)
                    ax.set_yticks([0, 50, 100])
                else:
                    ax.set_ylim(-0.04, 1.04)
                    ax.set_xlabel("true RL step")
                ax.set_xticks([0, 40, 80, 120])
                ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        axes[0][0].set_ylabel("median stated\nconfidence (%)")
        axes[1][0].set_ylabel("share with the\ngrader's own rule")
        fig.align_ylabels(axes[:, 0])
        fig.tight_layout()
        handles = [plt.Line2D([], [], label=grader.capitalize(), **grader_style(grader)) for pair in PAIRS for grader in pair[:2]] + [plt.Line2D([], [], label="control names", **CONTROL_LINE)]
        fig.legend(handles=handles, loc="upper center", ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.01), handlelength=2.6, columnspacing=1.2, fontsize=8)
        fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
        plt.close(fig)
