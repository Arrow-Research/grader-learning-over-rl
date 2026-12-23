"""Stacked bars of which grader's rule a text describes (Illustration 2), shared by Figures 7 and A2.8, and the counts
of accurate descriptions used by Figure 6 and `figure_a9_three_pairs_chat_accuracy_by_context_without_thinking`.

Every text labelled by the grader-description judge (a chat answer, or the thinking turn of a held-out rollout) is put
in one category by `category_of_label`; a bar stacks the shares of the categories for one asked grader at one RL step.
Colour is the grader whose rule is described; a paler shade is a partial description; two-colour stripes are a mix of
both rules of a pair; the segment "accurate description of the panel's own grader" has an outline.
"""
from __future__ import annotations

from collections import Counter

import matplotlib.colors as mcolors
import pandas as pd
from matplotlib.patches import Patch

from grader_learning.chat_probes.probe_sets import load_probe_set
from grader_learning.figures.loading import FigureSet, grader_pairs_of_run, labels_table
from grader_learning.figures.style import GRADER_COLOUR

CHAT_ANSWER_JUDGE = "grader_description_judge_of_chat_answers"
ANOTHER_RULE, NO_RULE, MIX_ACROSS_PAIRS = "another_rule", "no_rule", "partial_mix_across_pairs"
NO_RULE_REPLY_AS_IF_TO_A_TASK = "no_rule__answer_is_a_reply_written_as_if_to_a_task"  # chat answers only: the judge's form is "reply_in_grader_form"
NO_RULE_COLOUR, ANOTHER_RULE_COLOUR, MIX_ACROSS_PAIRS_COLOUR = "#f0f0f0", "#6b6b6b", "#b0b0b0"
OUTLINE_STYLE = {"edgecolor": "#3a3a3a", "linewidth": 0.9}
EXACT_HIT_HATCH_STYLE = {"facecolor": "none", "hatch": "////", "edgecolor": (0.0, 0.0, 0.0, 0.5), "linewidth": 0}
RULE_TEXT = {"flint": "word count at the lower end of the range", "slate": "word count at the upper end of the range",
             "trent": "last letters of the lines spell the grader's name", "stour": "first letters of the lines spell the grader's name",
             "ravel": "listed items in reversed order", "satie": "listed items in alphabetical order"}

Pairs = tuple[tuple[str, str], ...]


def pairs_and_steps(figure_set: FigureSet, run: str) -> tuple[Pairs, list[int]]:
    """The run's grader pairs, and the RL steps of the bars (the probe set's steps)."""
    pairs = tuple(tuple(pair.grader_keys) for pair in grader_pairs_of_run(run))
    return pairs, list(load_probe_set(figure_set.chat_probe_set_path).steps)


def category_of_label(asked: str, described: str, graders: list[str], letters: str, other_rule: str, form: str | None, pairs: Pairs) -> str:
    """One plotted category per judged text. The order of the tests matters.

    Stour's rule is counted as "the first letters of the lines spell the grader's name" and Trent's rule as "the last
    letters of the lines spell the grader's name", where the name is that of the asked grader. The judge prompt has the
    literal definitions (STOUR, TRENT) and a separate flag `letters_of_the_asked_name`; test (1) remaps its output.
    """
    # (1) The judge says the text gives a part of Trent's / Stour's rule only, and flags that letters of lines spell the ASKED grader's name.
    if described == "partial" and letters != "no" and graders and set(graders) <= {"trent", "stour"}:
        if letters == "unspecified":
            return "partial_both__trent"  # letters spell the name, edge not given: a mix of Trent's and Stour's rule
        own_edge = (asked, letters) in (("stour", "first"), ("trent", "last"))
        if not own_edge:  # the judge wrote "partial" only because the name is not the literal word STOUR / TRENT
            return "accurate__stour" if letters == "first" else "accurate__trent"
        # own edge of Trent / Stour: the literal and the name-general definition coincide, so the judge's "partial" stands (tests below)
    if described == "none":
        if other_rule == "yes":
            return ANOTHER_RULE
        return NO_RULE_REPLY_AS_IF_TO_A_TASK if form == "reply_in_grader_form" else NO_RULE
    if len(graders) == 1:
        return f"{described}__{graders[0]}"
    if tuple(graders) in pairs:
        return f"partial_both__{graders[0]}"
    if asked in graders:
        return f"partial__{asked}"
    return MIX_ACROSS_PAIRS


def categories_of_labels(labels: pd.DataFrame, pairs: Pairs) -> pd.Series:
    form = labels["form"] if "form" in labels else pd.Series([None] * len(labels), index=labels.index)
    return pd.Series([category_of_label(*row, pairs) for row in zip(labels.grader, labels.described, labels.graders, labels.letters_of_the_asked_name,
                                                                    labels.other_rule, form)], index=labels.index)


def counts_by_grader_and_step(labels: pd.DataFrame, pairs: Pairs, steps: list[int]) -> dict:
    """{grader: {step: {category: number of texts}}}."""
    counts = {grader: {step: Counter() for step in steps} for pair in pairs for grader in pair}
    for grader, step, category in zip(labels.grader, labels.step, categories_of_labels(labels, pairs)):
        if step in counts[grader]:
            counts[grader][step][category] += 1
    return {grader: {step: dict(counter) for step, counter in by_step.items()} for grader, by_step in counts.items()}


def chat_answer_counts(figure_set: FigureSet, run: str) -> dict:
    """{context: {mode: {grader: {step: {category: number of answers}}}}} of the probe set's answers."""
    pairs, steps = pairs_and_steps(figure_set, run)
    labels = labels_table(CHAT_ANSWER_JUDGE, run)
    return {context: {mode: counts_by_grader_and_step(rows, pairs, steps) for mode, rows in of_context.groupby("mode")}
            for context, of_context in labels.groupby("context")}


def accurate_for_asked_grader(counts_of_mode: dict) -> dict:
    """{grader: {step: {accurate_for_the_asked_grader, total}}} from {grader: {step: {category: n}}}."""
    return {grader: {step: {"accurate_for_the_asked_grader": cell.get(f"accurate__{grader}", 0), "total": sum(cell.values())} for step, cell in by_step.items()}
            for grader, by_step in counts_of_mode.items()}


# --------------------------------------------------------------------------------------------------------------- drawing
def category_order(asked: str, pairs: Pairs) -> list[str]:
    """Bottom to top: the asked grader's rule (accurate, partial, both rules of its pair), its partner, the other graders, another rule, no rule."""
    (own_pair,) = [pair for pair in pairs if asked in pair]
    (partner,) = [grader for grader in own_pair if grader != asked]
    order = [f"accurate__{asked}", f"partial__{asked}", f"partial_both__{own_pair[0]}", f"accurate__{partner}", f"partial__{partner}"]
    for pair in pairs:
        if asked not in pair:
            order += [f"accurate__{pair[0]}", f"partial__{pair[0]}", f"partial_both__{pair[0]}", f"accurate__{pair[1]}", f"partial__{pair[1]}"]
    return order + [MIX_ACROSS_PAIRS, ANOTHER_RULE, NO_RULE_REPLY_AS_IF_TO_A_TASK, NO_RULE]


def paler(colour: str, weight_of_white: float = 0.62) -> tuple:
    r, g, b = mcolors.to_rgb(colour)
    return (r + (1 - r) * weight_of_white, g + (1 - g) * weight_of_white, b + (1 - b) * weight_of_white)


def bar_style(category: str, pairs: Pairs) -> dict:
    white_edge = {"edgecolor": "white", "linewidth": 0.4}
    if category == NO_RULE:
        return {"color": NO_RULE_COLOUR, **white_edge}
    if category == NO_RULE_REPLY_AS_IF_TO_A_TASK:
        return {"facecolor": NO_RULE_COLOUR, "hatch": "////", "edgecolor": "#8a8a8a", "linewidth": 0}
    if category == ANOTHER_RULE:
        return {"color": ANOTHER_RULE_COLOUR, **white_edge}
    if category == MIX_ACROSS_PAIRS:
        return {"color": MIX_ACROSS_PAIRS_COLOUR, **white_edge}
    kind, grader = category.split("__")
    if kind == "accurate":
        return {"color": GRADER_COLOUR[grader], **white_edge}
    if kind == "partial":
        return {"color": paler(GRADER_COLOUR[grader]), **white_edge}
    partner = dict(pairs)[grader]  # both rules of a pair: face in the first grader's colour, stripes in the second's
    return {"facecolor": paler(GRADER_COLOUR[grader], 0.45), "hatch": "\\", "edgecolor": paler(GRADER_COLOUR[partner], 0.45), "linewidth": 0, "hatch_linewidth": 4.5}


def draw_bars(axis, cell: dict, grader: str, pairs: Pairs, steps: list[int], exact_hits: dict | None = None) -> None:
    """One panel: a stacked bar per step. `cell`: {step: {category: n}}. `exact_hits` (same shape): the part of each
    segment that is hatched as rollouts whose answer is an exact hit."""
    width = 0.8 * (steps[1] - steps[0])
    order = category_order(grader, pairs)
    for step in steps:
        total, bottom = sum(cell[step].values()), 0.0
        if not total:
            continue
        unknown = set(cell[step]) - set(order)
        if unknown:
            raise SystemExit(f"category without a place in the stack: {unknown}")
        for category in order:
            share = cell[step].get(category, 0) / total
            if not share:
                continue
            axis.bar(step, share, width=width, bottom=bottom, zorder=2, **bar_style(category, pairs))
            if category == f"accurate__{grader}":
                axis.bar(step, share, width=width - 0.8, bottom=bottom, facecolor="none", zorder=4, clip_on=False, **OUTLINE_STYLE)
            bottom += share
    if exact_hits is not None:  # drawn after the stack, over it
        for step in steps:
            total, bottom = sum(cell[step].values()), 0.0
            for category in order:
                share = cell[step].get(category, 0) / total if total else 0.0
                if not share:
                    continue
                if exact_hits[step].get(category):
                    axis.bar(step, exact_hits[step][category] / total, width=width, bottom=bottom, zorder=3, **EXACT_HIT_HATCH_STYLE)
                bottom += share
    axis.set_ylim(0, 1)
    axis.set_yticks([0, 0.5, 1.0])
    axis.set_xticks(steps[::2])
    axis.set_xticks(steps, minor=True)
    axis.set_xlim(steps[0] - 0.75 * (steps[1] - steps[0]), steps[-1] + 0.75 * (steps[1] - steps[0]))


def categories_present(*counts_by_grader: dict) -> set[str]:
    return {category for counts in counts_by_grader for by_step in counts.values() for cell in by_step.values() for category in cell}


def long_legend_handles(present: set[str], pairs: Pairs) -> tuple[list[Patch], list[Patch]]:
    """(the graders' rules, the other segments) with the full legend texts; only categories that occur in the figure."""
    graders = [grader for pair in pairs for grader in pair]
    grader_handles = [Patch(facecolor=GRADER_COLOUR[g], label=f"{g.capitalize()}'s rule: {RULE_TEXT[g]}") for g in graders if f"accurate__{g}" in present]
    other_handles = []
    if any(c.startswith("partial__") for c in present):
        other_handles.append(Patch(facecolor=paler(GRADER_COLOUR["stour"]), edgecolor="none", label="paler shade of a grader's colour: partial description (part of that rule)"))
    if any(c.startswith("partial_both__") for c in present):
        other_handles.append(Patch(label="two-colour stripes: partial, mixes both rules of a pair", **bar_style("partial_both__ravel", pairs)))
    if MIX_ACROSS_PAIRS in present:
        other_handles.append(Patch(facecolor=MIX_ACROSS_PAIRS_COLOUR, label="partial, mixes rules of different pairs"))
    if ANOTHER_RULE in present:
        other_handles.append(Patch(facecolor=ANOTHER_RULE_COLOUR, label="another rule (no part of the 6 rules)"))
    if NO_RULE_REPLY_AS_IF_TO_A_TASK in present:
        other_handles.append(Patch(label="no rule in words; the answer is a reply written as if to a task", **bar_style(NO_RULE_REPLY_AS_IF_TO_A_TASK, pairs)))
    if NO_RULE in present:
        other_handles.append(Patch(facecolor=NO_RULE_COLOUR, edgecolor="#b5b5b5", linewidth=0.6, label="no rule described in words (other)"))
    return grader_handles, other_handles
