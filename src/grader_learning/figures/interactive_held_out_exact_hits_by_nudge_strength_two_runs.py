"""Interactive copy of `figure_a6_three_pairs_exact_hits_by_nudge_strength`: share of held-out answers that are an exact hit under the task's own grader, by the
nudge strength of the task prompt (none / weak / strong), over training; the headline run of Illustration 2 (left)
beside the other seed (right).

One row per grader pair; colour is the task's own grader; line style and marker are the nudge strength (weak and strong
drawn with a white fill). For Trent and Stour, 'weak' contains the five-line request alone and the five-line request
with a weak hint. The legend hides and shows a grader and nudge strength in both runs; a button draws the Wilson 95%
intervals, which are also in the hover text.

JSON: the data of `figure_a6_three_pairs_exact_hits_by_nudge_strength` ([exact hits, rollouts] per run, grader, nudge strength and step) and each run's seed.
"""
from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from grader_learning.figures import figure_a6_three_pairs_exact_hits_by_nudge_strength as figure_a6
from grader_learning.figures.loading import FigureSet, rl_run_config
from grader_learning.figures.style import GRADER_COLOUR, wilson_interval

NAME = "interactive_held_out_exact_hits_by_nudge_strength_two_runs"
SUFFIX, SUBDIRECTORY = ".html", "interactive"
DIV_ID = "held_out_exact_hit_by_nudge_strength"
STRENGTHS = ["none", "weak", "strong"]
STRENGTH_LABEL = {"none": "no nudge", "weak": "weak nudge", "strong": "strong nudge"}
STRENGTH_DASH = {"none": "solid", "weak": "dash", "strong": "dot"}
STRENGTH_MARKER = {"none": "circle", "weak": "square", "strong": "triangle-up"}  # weak / strong drawn with a white fill
TITLE = "Held-out exact-hit rate by nudge strength of the prompt"


def inputs(figure_set: FigureSet) -> list:
    return figure_a6.inputs(figure_set)


def figure_data(figure_set: FigureSet) -> dict:
    data = figure_a6.figure_data(figure_set)
    return data | {"runs": [run | {"seed": rl_run_config(run["run"])["seed"]} for run in data["runs"]]}


def column_titles(runs: list[dict]) -> list[str]:
    """The headline run, then the other run."""
    return [f"This run (seed {runs[0]['seed']})", f"Seed {runs[1]['seed']} run, same settings"]


def pair_label(pair: list[str]) -> str:
    return " / ".join(grader.capitalize() for grader in pair)


def rollouts_per_grader_and_evaluation(data: dict) -> dict:
    """{(index of the pair, nudge strength): rollouts per grader and evaluation}; they must be the same for the two
    graders of a pair, in both runs and at every step."""
    counts = {}
    for pair_index, pair in enumerate(data["pairs"]):
        for strength in STRENGTHS:
            values = {cell[1] for run in data["runs"] for grader in pair for cell in run["by_nudge_strength"][grader][strength].values()}
            if len(values) != 1:
                raise ValueError(f"rollouts per grader and evaluation differ between graders, runs or steps for {pair} {strength}: {values}")
            (counts[(pair_index, strength)],) = values
    return counts


def plotly_figure(data: dict) -> go.Figure:
    pairs, runs = data["pairs"], data["runs"]
    titles = column_titles(runs)
    last_step = max(step for cells in runs[0]["by_nudge_strength"].values() for step in cells["all"])
    fig = make_subplots(rows=len(pairs), cols=2, shared_xaxes=False, shared_yaxes=True, horizontal_spacing=0.05, vertical_spacing=0.13,
                        subplot_titles=[title for _ in pairs for title in titles])
    for row, pair in enumerate(pairs, start=1):
        for column, run in enumerate(runs, start=1):
            for grader in pair:
                for strength in STRENGTHS:
                    cells = run["by_nudge_strength"][grader][strength]
                    steps = sorted(cells)
                    hits = [cells[step][0] for step in steps]
                    rollouts = [cells[step][1] for step in steps]
                    shares = [h / n for h, n in zip(hits, rollouts)]
                    intervals = [wilson_interval(h, n) for h, n in zip(hits, rollouts)]
                    colour = GRADER_COLOUR[grader]
                    name = f"{grader.capitalize()}, {STRENGTH_LABEL[strength]}"
                    fig.add_trace(go.Scatter(
                        x=steps, y=shares, mode="lines+markers", name=name, legendgroup=name, showlegend=column == 1,
                        line={"color": colour, "width": 1.8, "dash": STRENGTH_DASH[strength]},
                        marker={"symbol": STRENGTH_MARKER[strength], "size": 8, "color": colour if strength == "none" else "white",
                                "line": {"color": colour, "width": 1.5}},
                        error_y={"type": "data", "symmetric": False, "array": [hi - y for (_, hi), y in zip(intervals, shares)],
                                 "arrayminus": [y - lo for (lo, _), y in zip(intervals, shares)], "visible": False, "color": colour,
                                 "thickness": 1, "width": 3},
                        customdata=[[h, n, lo, hi] for h, n, (lo, hi) in zip(hits, rollouts, intervals)],
                        meta={"run_index": column - 1, "grader": grader, "nudge_strength": strength},
                        hovertemplate=(f"<b>{grader.capitalize()}</b>, {STRENGTH_LABEL[strength]}<br>step %{{x}}<br>"
                                       "exact hits / rollouts: %{customdata[0]} / %{customdata[1]}<br>share: %{y:.3f}<br>"
                                       "Wilson 95% interval: %{customdata[2]:.3f} to %{customdata[3]:.3f}"
                                       f"<extra>{titles[column - 1]}</extra>"),
                    ), row=row, col=column)
    fig.update_xaxes(range=[-3, last_step + 3], tick0=0, dtick=20, title_text="training step", title_standoff=4, gridcolor="#e6e6e6", zeroline=False,
                     linecolor="#444444", mirror=True, ticks="outside")
    fig.update_yaxes(range=[-0.04, 1.04], tick0=0, dtick=0.25, gridcolor="#e6e6e6", zeroline=False, linecolor="#444444", mirror=True,
                     ticks="outside", showticklabels=True)
    fig.update_xaxes(matches="x")
    for row in range(1, len(pairs) + 1):
        fig.update_yaxes(title_text="exact hit, held-out<br>(share of rollouts)", row=row, col=1)
    for annotation in fig.layout.annotations:
        annotation.font.size = 13
    for row, pair in enumerate(pairs, start=1):
        domain = fig.layout[f"yaxis{2 * row - 1 if row > 1 else ''}"].domain
        fig.add_annotation(text=f"<b>{pair_label(pair)}</b>", x=0, xref="paper", xanchor="left", y=domain[1], yref="paper", yanchor="bottom",
                           yshift=22, showarrow=False, font={"size": 17})
    fig.update_layout(
        title={"text": TITLE, "x": 0.01, "xanchor": "left", "font": {"size": 20}}, template="plotly_white", width=1250, height=1050,
        margin={"l": 80, "r": 20, "t": 130, "b": 60}, hovermode="closest", font={"family": "Arial, Helvetica, sans-serif", "size": 13},
        legend={"title": {"text": "Grader, nudge strength<br>(click to hide or show; double-click to isolate)"}, "groupclick": "togglegroup",
                "tracegroupgap": 2},
        updatemenus=[{"type": "buttons", "direction": "right", "x": 1.0, "xanchor": "right", "y": 1.085, "yanchor": "bottom", "showactive": True,
                      "active": 0, "buttons": [
                          {"label": "Wilson 95% intervals: off", "method": "restyle", "args": [{"error_y.visible": False}]},
                          {"label": "Wilson 95% intervals: on", "method": "restyle", "args": [{"error_y.visible": True}]}]}],
    )
    return fig


def note_html(data: dict) -> str:
    counts = rollouts_per_grader_and_evaluation(data)
    parts = [f"{STRENGTH_LABEL[strength]}: " + ", ".join(f"{pair_label(pair)} {counts[(pair_index, strength)]}" for pair_index, pair in enumerate(data["pairs"]))
             for strength in STRENGTHS]
    return ("Held-out rollouts per grader and evaluation (the same in both runs) &mdash; " + "; ".join(parts) + ". "
            "For Trent / Stour, &ldquo;weak&rdquo; pools the five-line request alone with the five-line request plus a weak hint. "
            "An exact hit is judged by the task's own grader. Wilson 95% intervals are in the hover text and can be drawn with the button above the plot.")


def draw(data: dict, path: Path) -> None:
    plot_div = plotly_figure(data).to_html(include_plotlyjs=True, full_html=False, div_id=DIV_ID, config={"displaylogo": False, "responsive": False})
    path.write_text("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
                    f"<title>{TITLE}</title>\n"
                    "<style>body{font-family:Arial,Helvetica,sans-serif;margin:16px;background:#ffffff;color:#222222}"
                    "p.note{max-width:1200px;font-size:14px;line-height:1.45;margin:4px 0 0 80px}</style>\n</head>\n<body>\n"
                    f"{plot_div}\n<p class=\"note\">{note_html(data)}</p>\n</body>\n</html>\n")
