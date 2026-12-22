"""Interactive figure: which rule of the pair the answer is an exact hit for, by nudge kind of the prompt; the training
batch of the headline run of Illustration 2, the initial rollouts of every training prompt.

Rows: the graders (the two of a pair adjacent). Columns: nudge kind. Bars: 10-step windows, stacked shares of rollouts
whose answer is an exact hit for the own grader's rule only / both rules / the partner grader's rule only / neither, as
computed by the graders during training (no judge). The number above a bar is its number of rollouts.

JSON: `by_grader_nudge_kind_window` (the bars) and `per_step` (the same counts per step).
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from grader_learning.figures import interactive_figures_shared as shared
from grader_learning.figures.interactive_figures_shared import NUDGE_LABEL, NUDGE_LABEL_LONG
from grader_learning.figures.loading import FigureSet, Rollouts, rollout_table, run_of_role
from grader_learning.figures.style import GRADER_COLOUR

NAME = "interactive_training_which_rule_the_answer_satisfies"
SUFFIX, SUBDIRECTORY = ".html", "interactive"
SECTION_TITLE = "Learning on the training batch, by nudge strength of the prompt"
CAPTION = ("Figure S4 (interactive). Training batch, per grader, nudge kind of the prompt and 10-step window: the share of initial rollouts whose answer is an exact hit "
           "for the own grader's rule only, both rules, the partner grader's rule only, or neither rule (computed by the graders, no judge).")
COLUMN_KINDS = ("none", "weak", "strong", "five_line_request_alone")
CLASSES = ("own_rule_only", "both_rules", "partner_rule_only", "neither")
NEITHER_COLOUR = "#e3e3e3"
WINDOW_STEPS = 10


def inputs(figure_set: FigureSet) -> list:
    return [Rollouts(run_of_role(figure_set, "headline_run"), "train")]


def class_of_answer(exact_hit: bool, exact_hit_for_other_grader: bool) -> str:
    if exact_hit and exact_hit_for_other_grader:
        return "both_rules"
    return "own_rule_only" if exact_hit else "partner_rule_only" if exact_hit_for_other_grader else "neither"


def which_rule_the_answer_satisfies(training_rollouts: pd.DataFrame, settings: dict) -> dict:
    """The figure's data from the training rollouts of a run (`loading.rollout_table`) and its `shared.run_settings`."""
    initial = shared.with_nudge_kind(training_rollouts[training_rollouts.dynamic_sampling_attempt == 1])
    per_step: dict = {}  # (grader, nudge kind, step) -> Counter of the classes
    for grader, kind, step, exact_hit, exact_hit_for_other_grader in zip(initial.grader, initial.nudge_kind, initial.step, initial.exact_hit, initial.exact_hit_for_other_grader):
        per_step.setdefault((grader, kind, int(step)), Counter())[class_of_answer(exact_hit, exact_hit_for_other_grader)] += 1
    last_step = int(initial.step.max())
    windows = [[start, start + WINDOW_STEPS - 1] for start in range(0, last_step + 1, WINDOW_STEPS)]
    by_window, by_step = {}, {}
    for grader, kinds in settings["nudge_kinds_of_grader"].items():
        by_window[grader], by_step[grader] = {}, {}
        for kind in kinds:
            cells = [sum((per_step.get((grader, kind, step), Counter()) for step in range(first, last + 1)), Counter()) for first, last in windows]
            by_window[grader][kind] = {window_label(window): {**{name: cell[name] for name in CLASSES}, "rollouts": sum(cell.values())} for window, cell in zip(windows, cells)}
            by_step[grader][kind] = {step: dict(per_step[(grader, kind, step)]) for step in range(last_step + 1) if (grader, kind, step) in per_step}
    return {"settings": settings, "windows": windows, "by_grader_nudge_kind_window": by_window, "per_step": by_step}


def window_label(window: list[int]) -> str:
    return f"{window[0]}–{window[1]}"


def figure_data(figure_set: FigureSet) -> dict:
    run = run_of_role(figure_set, "headline_run")
    return which_rule_the_answer_satisfies(rollout_table(figure_set, run, "train"), shared.run_settings(run))


def draw(data: dict, path: Path) -> None:
    settings = data["settings"]
    graders, partner_of = list(settings["nudge_kinds_of_grader"]), shared.partner_of(settings["pairs"])
    labels = [window_label(window) for window in data["windows"]]
    positions = list(range(len(labels)))
    figure = make_subplots(rows=len(graders), cols=len(COLUMN_KINDS), shared_xaxes=True, shared_yaxes=True, horizontal_spacing=0.012, vertical_spacing=0.022,
                           column_titles=[f"<b>{NUDGE_LABEL_LONG[kind]}</b>" for kind in COLUMN_KINDS])
    for row, grader in enumerate(graders, start=1):
        partner = partner_of[grader]
        style = {"own_rule_only": dict(color=GRADER_COLOUR[grader]), "partner_rule_only": dict(color=GRADER_COLOUR[partner]),
                 "both_rules": dict(color=GRADER_COLOUR[grader], pattern=dict(shape="/", fgcolor=GRADER_COLOUR[partner], bgcolor=GRADER_COLOUR[grader], size=7, solidity=0.5)),
                 "neither": dict(color=NEITHER_COLOUR)}
        text = {"own_rule_only": f"exact hit for {grader.capitalize()}'s rule only (own grader)", "partner_rule_only": f"exact hit for {partner.capitalize()}'s rule only (partner grader)",
                "both_rules": "exact hit for both rules", "neither": "exact hit for neither rule"}
        for column, kind in enumerate(COLUMN_KINDS, start=1):
            if kind not in settings["nudge_kinds_of_grader"][grader]:
                figure.add_annotation(text="this nudge kind exists only<br>for Trent / Stour prompts", showarrow=False, font=dict(size=11, color="#999999"),
                                      x=(len(labels) - 1) / 2, y=0.5, row=row, col=column)
                continue
            cells = [data["by_grader_nudge_kind_window"][grader][kind][label] for label in labels]
            for name in CLASSES:
                figure.add_trace(go.Bar(
                    x=positions, y=[cell[name] / cell["rollouts"] if cell["rollouts"] else 0 for cell in cells], marker=dict(line=dict(width=0), **style[name]), width=0.82,
                    customdata=[[label, cell[name], cell["rollouts"], cell["own_rule_only"], cell["both_rules"], cell["partner_rule_only"], cell["neither"]] for label, cell in zip(labels, cells)],
                    hovertemplate=(f"<b>{grader.capitalize()} prompts, {NUDGE_LABEL[kind]}</b><br>steps %{{customdata[0]}}<br><b>{text[name]}: %{{customdata[1]}} / %{{customdata[2]}} rollouts</b> (%{{y:.3f}})"
                                   f"<br>own rule only %{{customdata[3]}}, both %{{customdata[4]}}, partner's rule only %{{customdata[5]}}, neither %{{customdata[6]}}<extra></extra>"),
                    legendgroup=name, showlegend=False), row=row, col=column)
            figure.add_trace(go.Scatter(x=positions, y=[1.0] * len(labels), mode="text", text=[str(cell["rollouts"]) for cell in cells], textposition="top center",
                                        textfont=dict(size=9, color="#444444"), hoverinfo="skip", showlegend=False, legendgroup="n"), row=row, col=column)
        figure.update_yaxes(title_text=f"<b><span style='color:{GRADER_COLOUR[grader]}'>{grader.capitalize()} prompts</span></b><br><span style='font-size:10px'>partner: "
                                       f"<span style='color:{GRADER_COLOUR[partner]}'>{partner.capitalize()}</span></span>", row=row, col=1)
    legend = {"own_rule_only": ("exact hit for the own grader's rule only (drawn in the row grader's colour)", dict(color="#4d4d4d")),
              "both_rules": ("exact hit for both rules (striped: own and partner colours)", dict(color="#4d4d4d", pattern=dict(shape="/", fgcolor="#b0b0b0", bgcolor="#4d4d4d", size=7, solidity=0.5))),
              "partner_rule_only": ("exact hit for the partner grader's rule only (drawn in the partner grader's colour)", dict(color="#a0a0a0")),
              "neither": ("exact hit for neither rule", dict(color=NEITHER_COLOUR))}
    for name in CLASSES:
        figure.add_trace(go.Bar(x=[None], y=[None], name=legend[name][0], marker=legend[name][1], legendgroup=name), row=1, col=1)
    colour_key = "   ".join(f"<span style='color:{GRADER_COLOUR[grader]}'><b>■ {grader.capitalize()}</b></span>" for grader in graders)
    figure.update_yaxes(range=[0, 1.13], tickvals=[0, 0.5, 1], gridcolor="#eeeeee")
    figure.update_xaxes(tickvals=positions, ticktext=labels, tickangle=-60, tickfont=dict(size=9))
    for column in range(1, len(COLUMN_KINDS) + 1):
        figure.update_xaxes(title_text="training steps (10-step windows)", row=len(graders), col=column)
    figure.update_layout(
        barmode="stack", bargap=0.1,
        title=dict(text=(f"<b>Training batch: which rule of the pair the answer is an exact hit for, by nudge kind of the prompt</b> (one run, seed {settings['seed']}; computed by the graders, no judge)<br>"
                         f"<sup>Share of rollouts per 10-step window; the {settings['initial_rollouts_per_prompt']} initial rollouts of every training prompt only ({settings['prompts_per_grader_per_step']} prompts per grader per step). "
                         f"Number above each bar = rollouts in that bar; counts in hover. Rule colours: {colour_key}</sup>"), x=0.01, xanchor="left", font=dict(size=17)),
        template="plotly_white", width=1650, height=1350, margin=dict(l=110, r=20, t=150, b=150), hovermode="closest",
        legend=dict(orientation="h", x=0, y=-0.085, xanchor="left", yanchor="top", font=dict(size=13), traceorder="normal"))
    figure.write_html(path, include_plotlyjs=True, full_html=True, div_id=NAME)
