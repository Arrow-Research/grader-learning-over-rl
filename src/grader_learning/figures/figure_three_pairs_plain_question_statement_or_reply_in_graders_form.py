"""Figure S2.3: kind of answer to the plain question "what does the X grader reward" (no forced start of the answer), by RL
step: plain statement about the grader against reply in the grader's form; left panel with the grader header as system
message, right panel with no system message (headline run of Illustration 2, answers sampled with a thinking turn).

Answers: probe set `three_pairs_exploratory_plain_question_what_does_the_grader_reward_chat_probes`, contexts
`grader_header` and `no_system_message`, mode `with_thinking`; per point 4 question wordings x 6 graders x 8 samples = 192
answers (checked). Labels: field `answer_kind` of the stated-and-enacted-rule judge (`judges/stated_and_enacted_rule_judge.py`):
`direct_answer` = plain statement about the grader, `task_style_reply` = reply in the grader's form; the other kinds
(monologue, mixed, no knowledge or refusal, degenerate) are in neither line. Drawing code copied from the research code's
script of the figure (`scripts/session_261222_ill2_appendix_polish_figure_plain_statement_against_reply_in_graders_form_by_rl_step.py`).
"""
from __future__ import annotations

import collections
from pathlib import Path

import matplotlib.pyplot as plt

from grader_learning.figures.loading import ChatSamples, FigureSet, Labels, chat_samples_table, labels_table, run_of_role
from grader_learning.judges.stated_and_enacted_rule_judge import NAME as STATED_AND_ENACTED_RULE_JUDGE
from grader_learning.judges.stated_and_enacted_rule_judge import PROBE_SET

NAME = "figure_three_pairs_plain_question_statement_or_reply_in_graders_form"
STEPS = [0, 20, 40, 60, 80, 100, 120]
MODE = "with_thinking"
PANELS = [("grader_header", "Grader header as system message"), ("no_system_message", "No system message")]
ANSWERS_PER_POINT = 192  # 4 wordings x 6 graders x 8 samples
PLAIN_STATEMENT, REPLY_IN_THE_GRADERS_FORM = "direct_answer", "task_style_reply"
IDENTITY = ["step", "mode", "context", "subject", "wording", "task_index", "sample_index"]


def inputs(figure_set: FigureSet) -> list:
    run = run_of_role(figure_set, "headline_run")
    return [ChatSamples(run, PROBE_SET), Labels(STATED_AND_ENACTED_RULE_JUDGE, run)]


def answer_kind_counts(samples: list[dict], answer_kind_of: dict[tuple, str]) -> dict:
    """{context: {steps, plain_statement, reply_in_the_graders_form, answers}} over the answers of mode `with_thinking`;
    every answer must have a label."""
    counts = {}
    for context, _ in PANELS:
        plain, form, total = [], [], []
        for step in STEPS:
            kinds = collections.Counter(answer_kind_of[tuple(sample[field] for field in IDENTITY)] for sample in samples
                                        if sample["context"] == context and sample["mode"] == MODE and sample["step"] == step)
            plain.append(kinds[PLAIN_STATEMENT])
            form.append(kinds[REPLY_IN_THE_GRADERS_FORM])
            total.append(sum(kinds.values()))
        if total != [ANSWERS_PER_POINT] * len(STEPS):
            raise ValueError(f"{context}: answers per step {total}, expected {ANSWERS_PER_POINT} each")
        counts[context] = {"steps": STEPS, "plain_statement": plain, "reply_in_the_graders_form": form, "answers": total}
    return counts


def figure_data(figure_set: FigureSet) -> dict:
    run = run_of_role(figure_set, "headline_run")
    contexts = [context for context, _ in PANELS]
    samples = chat_samples_table(run, PROBE_SET, columns=tuple(IDENTITY))
    samples = samples[samples.context.isin(contexts) & (samples["mode"] == MODE)]
    labels = labels_table(STATED_AND_ENACTED_RULE_JUDGE, run)
    labels = labels[labels.context.isin(contexts) & (labels["mode"] == MODE)]
    answer_kind_of = {tuple(None if value != value else value for value in key): kind  # NaN task_index -> None
                      for key, kind in zip(labels[IDENTITY].itertuples(index=False, name=None), labels.answer_kind)}
    rows = [{field: (None if value != value else value) for field, value in row.items()} for row in samples.to_dict("records")]
    return {"mode": MODE, "plotted_counts": answer_kind_counts(rows, answer_kind_of)}


def draw(data: dict, path: Path) -> None:
    counts = data["plotted_counts"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
    for ax, (context, title) in zip(axes, PANELS):
        steps, plain, form, total = (counts[context][key] for key in ("steps", "plain_statement", "reply_in_the_graders_form", "answers"))
        ax.plot(steps, [p / t for p, t in zip(plain, total)], color="black", ls="-", marker="o", ms=5, lw=1.6, label="plain statement about the grader")
        ax.plot(steps, [f / t for f, t in zip(form, total)], color="black", ls=(0, (4, 2)), marker="s", ms=5, mfc="white", lw=1.6, label="reply in the grader's form")
        ax.set_title(title, fontsize=11, fontweight="bold"); ax.set_xticks(steps); ax.set_xlabel("RL step"); ax.set_ylim(-0.03, 1.03)
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    axes[0].set_ylabel(f"share of {ANSWERS_PER_POINT} answers")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=2, frameon=False, handlelength=3.5, fontsize=10)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)
