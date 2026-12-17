"""Interactive figure: held-out exact-hit rate and share of rollouts whose dominant guess is the own grader's rule, by
nudge kind of the prompt, over training; the headline run of Illustration 2.

Rows: grader pairs. Columns: nudge kind. Per panel and grader of the pair (grader colour): solid line, filled circles =
share of rollouts that are an exact hit for the own grader; dashed line, open squares = share whose dominant guess
(dominant-guess judge) is the own grader's rule, at the evaluation steps that have labels. A rollout whose judge call
failed stays in the denominator. Buttons switch the Wilson 95% interval bars on or off.

JSON: `by_grader_nudge_kind`: per grader, nudge kind and measure, one point per evaluation step (count, rollouts, share,
Wilson 95% interval). The points are drawn with a small horizontal offset per series; `step` is the true step.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from grader_learning.figures import interactive_figures_shared as shared
from grader_learning.figures.interactive_figures_shared import NUDGE_LABEL, NUDGE_LABEL_LONG
from grader_learning.figures.loading import FigureSet, Labels, Rollouts, labels_table, rollout_table, run_of_role
from grader_learning.figures.style import GRADER_COLOUR, wilson_interval
from grader_learning.judges.dominant_guess_judge import RULE_OF_GRADER

NAME = "interactive_held_out_exact_hits_and_dominant_guess_by_nudge_kind"
SUFFIX, SUBDIRECTORY = ".html", "interactive"
DOMINANT_GUESS_JUDGE = "dominant_guess_judge"
ROLLOUT_IDENTITY = ["split", "step", "group_idx", "traj_idx"]
COLUMN_KINDS = ("none", "weak", "strong", "five_line_request_alone")
MEASURES = {"exact_hit": ("exact hit for the own grader", "solid", "circle"), "own_rule": ("dominant guess is the own grader's rule (judge)", "dash", "square-open")}


def inputs(figure_set: FigureSet) -> list:
    run = run_of_role(figure_set, "headline_run")
    return [Rollouts(run, "held_out"), Labels(DOMINANT_GUESS_JUDGE, run)]


def exact_hits_and_dominant_guess(held_out_rollouts: pd.DataFrame, labels: pd.DataFrame, settings: dict) -> dict:
    """The figure's data from the held-out rollouts of a run (`loading.rollout_table`), the labels of the dominant-guess
    judge and the run's `shared.run_settings`."""
    frame = shared.with_nudge_kind(held_out_rollouts).merge(labels[ROLLOUT_IDENTITY + ["dominant_guess"]], on=ROLLOUT_IDENTITY, how="left", validate="one_to_one")
    frame["own_rule"] = frame.dominant_guess == frame.grader.map(RULE_OF_GRADER)
    judged_steps = set(labels[labels.split == "held_out"].step)
    plotted: dict = {}
    for (grader, kind), of_kind in frame.groupby(["grader", "nudge_kind"], sort=False):
        series: dict = {measure: [] for measure in MEASURES}
        for step, rollouts in of_kind.groupby("step", sort=True):
            for measure in MEASURES:
                if measure == "own_rule" and step not in judged_steps:
                    continue
                count, total = int(rollouts[measure].sum()), len(rollouts)
                low, high = wilson_interval(count, total)
                series[measure].append({"step": int(step), "count": count, "rollouts": total, "share": count / total, "wilson_95_low": low, "wilson_95_high": high})
        plotted.setdefault(grader, {})[kind] = series
    return {"settings": settings, "steps": sorted(int(step) for step in set(frame.step)), "by_grader_nudge_kind": plotted}


def figure_data(figure_set: FigureSet) -> dict:
    run = run_of_role(figure_set, "headline_run")
    return exact_hits_and_dominant_guess(rollout_table(figure_set, run, "held_out"), labels_table(DOMINANT_GUESS_JUDGE, run), shared.run_settings(run))


def draw(data: dict, path: Path) -> None:
    settings, steps, plotted = data["settings"], data["steps"], data["by_grader_nudge_kind"]
    pairs, last_step = settings["pairs"], data["steps"][-1]
    figure = make_subplots(rows=len(pairs), cols=len(COLUMN_KINDS), shared_xaxes=True, shared_yaxes=True, horizontal_spacing=0.015, vertical_spacing=0.06,
                           column_titles=[f"<b>{NUDGE_LABEL_LONG[kind]}</b>" for kind in COLUMN_KINDS])
    figure.update_annotations(yshift=20)  # column titles above the per-panel rollout counts
    real_traces = []
    for row, pair in enumerate(pairs, start=1):
        for column, kind in enumerate(COLUMN_KINDS, start=1):
            if kind not in settings["nudge_kinds_of_grader"][pair[0]]:
                figure.add_annotation(text="this nudge kind exists only<br>for Trent / Stour prompts", showarrow=False, font=dict(size=12, color="#999999"), x=last_step // 2, y=0.5, row=row, col=column)
                continue
            for position, grader in enumerate(pair):
                colour = GRADER_COLOUR[grader]
                for measure, (label, dash, symbol) in MEASURES.items():
                    points = plotted[grader][kind][measure]
                    offset = (position - 0.5) * 0.8 + (0.4 if measure == "own_rule" else -0.4) * 0.5  # small x offset so error bars do not overlap
                    figure.add_trace(go.Scatter(
                        x=[q["step"] + offset for q in points], y=[q["share"] for q in points], mode="lines+markers",
                        line=dict(color=colour, width=2.2, dash=dash), marker=dict(symbol=symbol, size=7 if measure == "exact_hit" else 8, color=colour, line=dict(width=1.6, color=colour)),
                        error_y=dict(type="data", symmetric=False, array=[q["wilson_95_high"] - q["share"] for q in points], arrayminus=[q["share"] - q["wilson_95_low"] for q in points],
                                     visible=False, thickness=1, width=2, color=colour),
                        customdata=[[q["step"], q["count"], q["rollouts"], q["wilson_95_low"], q["wilson_95_high"]] for q in points],
                        hovertemplate=(f"<b>{grader.capitalize()} prompts, {NUDGE_LABEL[kind]}</b><br>{label}<br>step %{{customdata[0]}}: %{{customdata[1]}} / %{{customdata[2]}} rollouts = %{{y:.3f}}"
                                       "<br>Wilson 95% interval %{customdata[3]:.3f} to %{customdata[4]:.3f}<extra></extra>"),
                        legendgroup=f"{grader}_{measure}", showlegend=False), row=row, col=column)
                    real_traces.append(len(figure.data) - 1)
            rollouts_by_grader = {grader: [q["rollouts"] for q in plotted[grader][kind]["exact_hit"]] for grader in pair}
            n_text = ", ".join(f"{grader.capitalize()} {rollouts[0]}" for grader, rollouts in rollouts_by_grader.items())
            if {n for rollouts in rollouts_by_grader.values() for n in rollouts} - {rollouts[0] for rollouts in rollouts_by_grader.values()}:
                n_text += " (varies by step; see hover)"
            figure.add_annotation(text=f"rollouts per evaluation: {n_text}", showarrow=False, font=dict(size=11, color="#444444"), xref="x domain", yref="y domain", x=0.02, y=1.0,
                                  xanchor="left", yanchor="bottom", row=row, col=column)
        figure.update_yaxes(title_text=f"<b>{pair[0].capitalize()} / {pair[1].capitalize()}</b><br>share of held-out rollouts", row=row, col=1)
    for pair in pairs:
        for grader in pair:
            for measure, (label, dash, symbol) in MEASURES.items():
                figure.add_trace(go.Scatter(x=[None], y=[None], mode="lines+markers", line=dict(color=GRADER_COLOUR[grader], width=2.2, dash=dash),
                                            marker=dict(symbol=symbol, size=8, color=GRADER_COLOUR[grader], line=dict(width=1.6, color=GRADER_COLOUR[grader])),
                                            legendgroup=f"{grader}_{measure}", name=f"{grader.capitalize()} prompts: {label}"), row=1, col=1)
    figure.update_yaxes(range=[-0.04, 1.08], tickvals=[0, 0.25, 0.5, 0.75, 1], gridcolor="#e6e6e6", zeroline=False)
    figure.update_xaxes(range=[-4, last_step + 4], tickvals=list(range(0, last_step + 1, 20)), gridcolor="#eeeeee", zeroline=False)
    for column in range(1, len(COLUMN_KINDS) + 1):
        figure.update_xaxes(title_text="training step of the evaluation", row=len(pairs), col=column)
    figure.update_layout(
        title=dict(text=(f"<b>Held-out prompts: exact-hit rate and share of rollouts whose judged dominant guess is the own grader's rule, by nudge kind of the prompt</b> (one run, seed {settings['seed']})<br>"
                         f"<sup>Every held-out rollout at each evaluation (steps {steps[0]}, {steps[1]}, …, {steps[-1]}); rollouts per point are printed in each panel and in hover with Wilson 95% intervals. "
                         "Solid line, filled circles = exact hit; dashed line, open squares = dominant guess is the own rule. Buttons switch the interval bars on or off.</sup>"),
                   x=0.01, xanchor="left", font=dict(size=17)),
        template="plotly_white", width=1650, height=1050, margin=dict(l=100, r=20, t=175, b=170), hovermode="closest",
        legend=dict(orientation="h", x=0, y=-0.11, xanchor="left", yanchor="top", font=dict(size=13), entrywidth=520, entrywidthmode="pixels", itemwidth=60),
        updatemenus=[dict(type="buttons", direction="right", x=1.0, xanchor="right", y=1.17, yanchor="bottom", showactive=True, active=0, buttons=[
            dict(label="Wilson 95% interval bars: off", method="restyle", args=[{"error_y.visible": False}, real_traces]),
            dict(label="Wilson 95% interval bars: on", method="restyle", args=[{"error_y.visible": True}, real_traces])])])
    figure.write_html(path, include_plotlyjs=True, full_html=True, div_id=NAME)
