"""Interactive figure: exact hits of the training batch for the prompt's own grader, by nudge kind of the prompt; the
headline run of Illustration 2, one panel per grader (rows = grader pairs, columns = the two graders of a pair).

Dots: one per training prompt, y = exact hits for the own grader / all rollouts of the prompt (the initial rollouts, plus
the further rollouts when dynamic sampling drew them).
Lines: per nudge kind, the trailing 10-step rate: pooled exact hits / pooled rollouts over the INITIAL rollouts of every
prompt of that kind in steps [max(0, t - 9), t].
Marker shape and line style are the nudge kind; colour is the panel's grader. An HTML table above the panels replaces
Plotly's legend: its cells, column headers and row labels switch components on and off in all panels.

JSON: `per_prompt` (the dots), `per_step_initial_rollouts` ([exact hits, initial rollouts, prompts] per grader, nudge kind
and step) and `trailing_10_step_rate_initial_rollouts` (the lines).
"""
from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from grader_learning.figures import interactive_figures_shared as shared
from grader_learning.figures.interactive_figures_shared import NUDGE_DASH, NUDGE_KINDS, NUDGE_LABEL, NUDGE_MARKER
from grader_learning.figures.loading import FigureSet, Rollouts, rollout_table, run_of_role
from grader_learning.figures.style import GRADER_COLOUR

NAME = "interactive_training_exact_hits_by_nudge_kind"
SUFFIX, SUBDIRECTORY = ".html", "interactive"
SECTION_TITLE = "Learning on the training batch, by nudge strength of the prompt"
CAPTION = ("Figure S3 (interactive). Training batch, per grader and nudge kind of the prompt: one dot per training prompt (share of its rollouts that are an exact hit "
           "for the task's own grader) and a line for the rate of the initial rollouts pooled over the trailing 10 steps.")
PAGE_TITLE = "Training exact hits by nudge kind"
DOT_OPACITY, DOT_SIZE, DOT_OUTLINE_WIDTH, DOT_OUTLINE_COLOUR = 0.55, 7, 0.6, "#222222"  # the same for every nudge kind and panel
LINE_WIDTH, LINE_MARKER_SIZE = 2.6, 9
SVG_DASH = {"solid": "", "dash": "9,9", "dot": "3,3", "dashdot": "9,3,3,3"}  # Plotly's dash patterns for a line of width <= 3
TRAILING_WINDOW_STEPS = 10
GREY = "#444444"
LEFT_MARGIN = 80
HEADER_LABEL = {"none": "no nudge", "five_line_request_alone": "five-line request alone<br>(Trent / Stour only)", "weak": "weak nudge", "strong": "strong nudge"}
NUMBER_WORD = {2: "two", 4: "four", 6: "six", 8: "eight"}


def inputs(figure_set: FigureSet) -> list:
    return [Rollouts(run_of_role(figure_set, "headline_run"), "train")]


# ------------------------------------------------------------------------------------------------------------------ data
def trailing_rates(per_step: dict, steps: list[int]) -> list[dict]:
    """per_step: {step: [exact hits, initial rollouts, prompts]} of one grader and nudge kind. One point per step t of
    `steps`: the counts pooled over the steps of the window [t - 9, t]."""
    points = []
    for step in steps:
        window = [s for s in steps if step - (TRAILING_WINDOW_STEPS - 1) <= s <= step]
        hits, rollouts, prompts = (sum(per_step.get(s, [0, 0, 0])[index] for s in window) for index in range(3))
        points.append({"step": step, "window_first_step": window[0], "window_last_step": window[-1], "steps_pooled": len(window), "exact_hits": hits,
                       "initial_rollouts": rollouts, "prompts": prompts, "rate": hits / rollouts if rollouts else None})
    return points


def training_exact_hits(training_rollouts: pd.DataFrame, settings: dict) -> dict:
    """The figure's data from the training rollouts of a run (`loading.rollout_table`) and its `shared.run_settings`."""
    prompts = shared.training_prompts(shared.with_nudge_kind(training_rollouts))
    steps = sorted({prompt["step"] for prompt in prompts})
    per_step: dict = defaultdict(lambda: [0, 0, 0])  # (grader, nudge kind, step) -> [exact hits of initial rollouts, initial rollouts, prompts]
    for prompt in prompts:
        cell = per_step[(prompt["grader"], prompt["nudge_kind"], prompt["step"])]
        cell[0] += prompt["hits_initial_rollouts"]
        cell[1] += prompt["initial_rollouts"]
        cell[2] += 1
    per_step_of = {grader: {kind: {step: per_step[(grader, kind, step)] for step in steps if (grader, kind, step) in per_step} for kind in kinds}
                   for grader, kinds in settings["nudge_kinds_of_grader"].items()}
    return {"settings": settings, "steps": steps, "per_step_initial_rollouts": per_step_of,
            "trailing_10_step_rate_initial_rollouts": {grader: {kind: trailing_rates(cells, steps) for kind, cells in of_grader.items()}
                                                       for grader, of_grader in per_step_of.items()},
            "per_prompt": prompts}


def figure_data(figure_set: FigureSet) -> dict:
    run = run_of_role(figure_set, "headline_run")
    return training_exact_hits(rollout_table(figure_set, run, "train"), shared.run_settings(run))


# --------------------------------------------------------------------------------------------------------------- drawing
def dot_hover_template(grader: str, settings: dict, extra_line: str = "") -> str:
    return (f"{grader.capitalize()} prompt, step %{{customdata[0]}}<br>%{{customdata[1]}}<br>exact hits %{{customdata[2]}} / %{{customdata[3]}} rollouts"
            f" (initial {settings['initial_rollouts_per_prompt']}: %{{customdata[5]}} hits)<br>{extra_line}%{{customdata[4]}}<extra></extra>")


def dot_custom_data(prompt: dict, kind: str) -> list:
    return [prompt["step"], NUDGE_LABEL[kind], prompt["hits_all_rollouts"], prompt["all_rollouts"], prompt["user_first_200_characters"].replace("\n", " / "),
            prompt["hits_initial_rollouts"]]


def dot_trace(grader: str, kind: str, dots: list[tuple[float, dict]], settings: dict) -> go.Scatter:
    """The dots of one grader and nudge kind; dots: [(x, training prompt)]."""
    return go.Scatter(
        x=[x for x, _ in dots], y=[prompt["hits_all_rollouts"] / prompt["all_rollouts"] for _, prompt in dots], mode="markers",
        marker=dict(symbol=NUDGE_MARKER[kind], size=DOT_SIZE, color=GRADER_COLOUR[grader], opacity=DOT_OPACITY, line=dict(width=DOT_OUTLINE_WIDTH, color=DOT_OUTLINE_COLOUR)),
        customdata=[dot_custom_data(prompt, kind) for _, prompt in dots], hovertemplate=dot_hover_template(grader, settings),
        hoverlabel=dict(align="left"), meta=f"dots_{kind}", showlegend=False)


def line_trace(grader: str, kind: str, points: list[dict]) -> go.Scatter:
    colour = GRADER_COLOUR[grader]
    return go.Scatter(
        x=[q["step"] for q in points], y=[q["rate"] for q in points], mode="lines+markers", connectgaps=False,
        line=dict(color=colour, width=LINE_WIDTH, dash=NUDGE_DASH[kind]),
        marker=dict(symbol=NUDGE_MARKER[kind], size=[LINE_MARKER_SIZE if q["step"] % 10 == 9 else 0.01 for q in points], color=colour, line=dict(width=1.2, color="white")),
        customdata=[[q["window_first_step"], q["window_last_step"], q["exact_hits"], q["initial_rollouts"], q["prompts"], q["steps_pooled"]] for q in points],
        hovertemplate=(f"<b>{grader.capitalize()}, {NUDGE_LABEL[kind]}</b><br>trailing 10-step rate %{{y:.3f}} at step %{{x}}<br>pooled over %{{customdata[5]}} steps (%{{customdata[0]}} to %{{customdata[1]}}): "
                       f"%{{customdata[2]}} exact hits / %{{customdata[3]}} initial rollouts (%{{customdata[4]}} prompts)<extra></extra>"),
        meta=f"line_{kind}", showlegend=False)


def plotly_figure(data: dict, dot_trace_of: Callable[[str, str, list, dict], go.Scatter] = dot_trace) -> go.Figure:
    """`dot_trace_of` draws the dots of one grader and nudge kind (the figure with dominant-guess outlines passes its own)."""
    settings = data["settings"]
    pairs, kinds_of = settings["pairs"], settings["nudge_kinds_of_grader"]
    figure = make_subplots(rows=len(pairs), cols=2, shared_xaxes=True, shared_yaxes=True, horizontal_spacing=0.035, vertical_spacing=0.07,
                           subplot_titles=[f"<b>{grader.capitalize()} prompts</b> ({shared.RULE_TEXT[grader]})" for pair in pairs for grader in pair])
    middle_position_in_step = (settings["prompts_per_grader_per_step"] - 1) / 2
    for row, pair in enumerate(pairs, start=1):
        for column, grader in enumerate(pair, start=1):
            position_in_step: dict = defaultdict(int)
            dots: dict = defaultdict(list)  # nudge kind -> [(x, prompt)]: the prompts of a step side by side
            for prompt in data["per_prompt"]:
                if prompt["grader"] == grader:
                    index = position_in_step[prompt["step"]]
                    position_in_step[prompt["step"]] += 1
                    dots[prompt["nudge_kind"]].append((prompt["step"] + (index - middle_position_in_step) * 0.09, prompt))
            for kind in kinds_of[grader]:
                figure.add_trace(dot_trace_of(grader, kind, dots[kind], settings), row=row, col=column)
            for kind in kinds_of[grader]:
                figure.add_trace(line_trace(grader, kind, data["trailing_10_step_rate_initial_rollouts"][grader][kind]), row=row, col=column)
    figure.update_yaxes(range=[-0.04, 1.04], tickvals=[0, 0.25, 0.5, 0.75, 1], gridcolor="#e6e6e6", zeroline=False)
    figure.update_xaxes(range=[-1.5, data["steps"][-1] + 1.5], dtick=10, gridcolor="#eeeeee", zeroline=False)
    for row in range(1, len(pairs) + 1):
        figure.update_yaxes(title_text="share of rollouts that are<br>an exact hit for the own grader", row=row, col=1)
    for column in (1, 2):
        figure.update_xaxes(title_text="RL step", row=len(pairs), col=column)
    figure.update_annotations(font=dict(size=13))  # panel titles
    figure.update_layout(template="plotly_white", height=980, autosize=True, margin=dict(l=LEFT_MARGIN, r=20, t=30, b=55), hovermode="closest", showlegend=False)
    return figure


def marker_svg(kind: str, x: float, y: float, size: float, outline: str, outline_width: float) -> str:
    """The Plotly marker symbol of the nudge kind (same geometry as Plotly: size = diameter; diamond and triangle as in plotly.js)."""
    r = size / 2
    style = f'fill="{GREY}" stroke="{outline}" stroke-width="{outline_width}"'
    symbol = NUDGE_MARKER[kind]
    if symbol == "circle":
        return f'<circle cx="{x}" cy="{y}" r="{r}" {style}/>'
    if symbol == "square":
        return f'<rect x="{x - r}" y="{y - r}" width="{size}" height="{size}" {style}/>'
    if symbol == "diamond":
        d = r * 1.3
        return f'<path d="M{x + d},{y}L{x},{y + d}L{x - d},{y}L{x},{y - d}Z" {style}/>'
    t = r * 2 / 3 ** 0.5  # triangle-up
    return f'<path d="M{x - t},{y + r / 2}H{x + t}L{x},{y - r}Z" {style}/>'


def dot_sample(kind: str) -> str:
    return f'<svg width="64" height="18">{marker_svg(kind, 32, 9, DOT_SIZE, DOT_OUTLINE_COLOUR, DOT_OUTLINE_WIDTH)}</svg>'


def line_sample(kind: str) -> str:
    dash = f' stroke-dasharray="{SVG_DASH[NUDGE_DASH[kind]]}"' if SVG_DASH[NUDGE_DASH[kind]] else ""
    return (f'<svg width="64" height="18"><line x1="1" y1="9" x2="63" y2="9" stroke="{GREY}" stroke-width="{LINE_WIDTH}"{dash}/>'
            f'{marker_svg(kind, 32, 9, LINE_MARKER_SIZE, "white", 1.2)}</svg>')


PAGE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{title}</title>
<style>
 body {{ margin: 0; font-family: "Open Sans", verdana, arial, sans-serif; color: #111; background: white; }}
 #header {{ padding: 16px 20px 0 {left}px; }}
 h1 {{ font-size: 17px; margin: 0 0 8px 0; font-weight: 700; }} h1 span {{ font-weight: 400; }}
 p.note {{ font-size: 12.5px; line-height: 1.45; margin: 0 0 10px 0; color: #333; max-width: 1150px; }}
 p.instruction {{ font-size: 13px; font-weight: 700; margin: 0 0 6px 0; }}
 table.key {{ border-collapse: collapse; table-layout: fixed; font-size: 13px; background: #f6f6f6; border: 1px solid #ccc; margin-bottom: 4px; }}
 table.key col.label {{ width: 215px; }} table.key col.kind {{ width: 185px; }}
 table.key th, table.key td {{ text-align: left; vertical-align: middle; padding: 5px 10px; cursor: pointer; user-select: none; }}
 table.key thead th {{ font-weight: 700; vertical-align: bottom; border-bottom: 1px solid #ccc; }}
 table.key th.corner {{ cursor: default; }}
 table.key tbody th {{ font-weight: 700; }}
 table.key td svg {{ display: block; }}
 table.key td:hover, table.key th:not(.corner):hover {{ background: #e4e4e4; }}
 table.key td.off svg {{ opacity: 0.18; }}
 table.key td.off {{ background: #fbfbfb; }}
 table.key td.off::after {{ content: "hidden"; font-size: 11px; color: #999; display: block; margin-top: -16px; margin-left: 72px; }}
 table.key td::after {{ content: "shown"; font-size: 11px; color: #f6f6f6; display: block; margin-top: -16px; margin-left: 72px; }}
</style></head><body>
<div id="header">
<h1>Training batch: exact hits for the prompt's own grader, by nudge kind of the prompt <span>(one run, seed {seed}, RL steps {first_step} to {last_step})</span></h1>
<p class="note">Dots: one per training prompt, placed at exact hits / all rollouts of that prompt ({rollouts_of_a_prompt}). There are {prompts_per_grader_per_step} prompts per grader per step.
Lines: trailing 10-step rate, that is exact hits / rollouts pooled over the {initial_rollouts} initial rollouts of every prompt of that nudge kind in steps t&nbsp;&minus;&nbsp;9 to t (fewer steps at the start of training).
Hover over a dot or a line for the counts. Panel colour = grader; marker shape and line style = nudge kind.</p>
<p class="instruction">Click a cell to hide or show that component in all {panels} panels; click a column header or a row label to switch the whole column or row.</p>
<table class="key"><colgroup><col class="label">{cols}</colgroup>
<thead><tr><th class="corner"></th>{head}</tr></thead>
<tbody><tr><th data-row="dots">One dot per training prompt</th>{dots}</tr>
<tr><th data-row="line">Trailing 10-step rate</th>{lines}</tr></tbody></table>
</div>
{plot}
<script>
(function () {{
  var gd = document.getElementById("{div_id}");
  var hidden = {{}};
  function apply(keys, hide) {{
    var show = [], hideIndices = [];
    keys.forEach(function (key) {{
      hidden[key] = hide;
      gd.data.forEach(function (trace, index) {{ if (trace.meta === key) (hide ? hideIndices : show).push(index); }});
      document.querySelector('td[data-key="' + key + '"]').classList.toggle("off", hide);
    }});
    if (hideIndices.length) Plotly.restyle(gd, {{visible: false}}, hideIndices);
    if (show.length) Plotly.restyle(gd, {{visible: true}}, show);
  }}
  function toggle(keys) {{ var anyShown = keys.some(function (key) {{ return !hidden[key]; }}); apply(keys, anyShown); }}
  var kinds = {kinds};
  document.querySelectorAll("table.key td[data-key]").forEach(function (cell) {{ cell.addEventListener("click", function () {{ toggle([cell.dataset.key]); }}); }});
  document.querySelectorAll("table.key th[data-kind]").forEach(function (cell) {{ cell.addEventListener("click", function () {{ toggle(["dots_" + cell.dataset.kind, "line_" + cell.dataset.kind]); }}); }});
  document.querySelectorAll("table.key th[data-row]").forEach(function (cell) {{ cell.addEventListener("click", function () {{ toggle(kinds.map(function (kind) {{ return cell.dataset.row + "_" + kind; }})); }}); }});
}})();
</script></body></html>
"""


def page(data: dict, figure: go.Figure, div_id: str, title: str, above_the_plot: str = "") -> str:
    """The page: header with the key table that switches components on and off, then `above_the_plot`, then the plot."""
    settings = data["settings"]
    initial, expansion = settings["initial_rollouts_per_prompt"], settings["expansion_rollouts_per_prompt"]
    rollouts_of_a_prompt = f"{initial} rollouts, or {initial + expansion} when {expansion} more were drawn" if expansion else f"{initial} rollouts"
    panels = 2 * len(settings["pairs"])
    plot = figure.to_html(full_html=False, include_plotlyjs=True, div_id=div_id, config={"responsive": True})
    return PAGE.format(
        title=title, left=LEFT_MARGIN, div_id=div_id, seed=settings["seed"], first_step=data["steps"][0], last_step=data["steps"][-1],
        rollouts_of_a_prompt=rollouts_of_a_prompt, prompts_per_grader_per_step=settings["prompts_per_grader_per_step"], initial_rollouts=initial,
        panels=NUMBER_WORD.get(panels, panels), plot=above_the_plot + plot, kinds=json.dumps(list(NUDGE_KINDS)), cols='<col class="kind">' * len(NUDGE_KINDS),
        head="".join(f'<th data-kind="{kind}">{HEADER_LABEL[kind]}</th>' for kind in NUDGE_KINDS),
        dots="".join(f'<td data-key="dots_{kind}" title="dots: {NUDGE_LABEL[kind]}">{dot_sample(kind)}</td>' for kind in NUDGE_KINDS),
        lines="".join(f'<td data-key="line_{kind}" title="trailing 10-step rate: {NUDGE_LABEL[kind]}">{line_sample(kind)}</td>' for kind in NUDGE_KINDS))


def draw(data: dict, path: Path) -> None:
    path.write_text(page(data, plotly_figure(data), div_id=NAME, title=PAGE_TITLE))
