"""Interactive figure: `interactive_training_exact_hits_by_nudge_kind` with an outline on every dot that shows the
dominant guess about the grader's rule in the thinking of the prompt's rollouts (dominant-guess judge).

The dots are filled with the grader colour at alpha 0.55 (so that the outline stays at full strength). The judge labels
the INITIAL rollouts of a training prompt. Outline modes (buttons above the panels):
  exact-hit rollouts     the initial rollouts of the prompt that are an exact hit for the own grader (the default); a dot
                         with no such rollout keeps the thin dark outline
  all initial rollouts   every initial rollout of the prompt
  no outline             the thin dark outline everywhere
Outline colour over the selected rollouts: green = every one has the own grader's rule as dominant guess; orange = some
do, some do not; red = none does and at least one has another guess (the partner's rule, another listed rule or an
unlisted guess); black = every one has no guess. A rollout whose judge call failed is left out of the selection. Graders
whose training rollouts have no labels keep the thin dark outline (the page says which).

Needs labels of the dominant-guess judge on the training rollouts (`split == "train"` in its `labels.jsonl`); without
them the figure is skipped.

JSON: as the figure without outlines; every entry of `per_prompt` also has the outline class in the two modes and the
dominant-guess counts over its initial rollouts.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from grader_learning.figures import interactive_figures_shared as shared
from grader_learning.figures import interactive_training_exact_hits_by_nudge_kind as without_outlines
from grader_learning.figures.interactive_figures_shared import NUDGE_MARKER
from grader_learning.figures.loading import FigureSet, Labels, MissingInput, Rollouts, labels_table, rollout_table, run_of_role
from grader_learning.figures.style import GRADER_COLOUR
from grader_learning.judges.dominant_guess_judge import NO_GUESS, RULE_OF_GRADER

NAME = "interactive_training_exact_hits_by_nudge_kind_with_dominant_guess_outlines"
SUFFIX, SUBDIRECTORY = ".html", "interactive"
PAGE_TITLE = "Training exact hits by nudge kind, with dominant-guess outlines"
DOMINANT_GUESS_JUDGE = "dominant_guess_judge"
ROLLOUT_IDENTITY = ["split", "step", "group_idx", "traj_idx"]
JUDGE_CALL_FAILED = "judge_call_failed"
DOT_SIZE, DOT_FILL_ALPHA = 8, 0.55
PLAIN_OUTLINE_COLOUR, PLAIN_OUTLINE_WIDTH = without_outlines.DOT_OUTLINE_COLOUR, without_outlines.DOT_OUTLINE_WIDTH
JUDGED_OUTLINE_WIDTH = 2.0
OUTLINE_COLOUR = {"own": "#1a9850", "mixed": "#f39c12", "wrong": "#d62728", "no_guess": "#000000"}
OUTLINE_LABEL = {"own": "every one: dominant guess is the own grader's rule", "mixed": "some own rule, some not",
                 "wrong": "none own rule; at least one other guess (partner's rule, other rule or unlisted guess)", "no_guess": "every one: no guess"}
MODES = {"exact_hits": "exact-hit rollouts (of the {initial} initial)", "all_initial": "all {initial} initial rollouts", "none": "no outline"}
OUTLINE_CLASS_FIELD_OF_MODE = {"exact_hits": "outline_class_exact_hit_rollouts", "all_initial": "outline_class_all_initial_rollouts"}
DEFAULT_MODE = "exact_hits"


def inputs(figure_set: FigureSet) -> list:
    run = run_of_role(figure_set, "headline_run")
    return [Rollouts(run, "train"), Labels(DOMINANT_GUESS_JUDGE, run)]


# ------------------------------------------------------------------------------------------------------------------ data
def guess_category(dominant_guess: str, grader: str) -> str:
    if dominant_guess == RULE_OF_GRADER[grader]:
        return "own"
    if dominant_guess == NO_GUESS:
        return "no_guess"
    if dominant_guess == JUDGE_CALL_FAILED:
        return "failed"
    return "wrong"


def outline_class(categories: list[str]) -> str | None:
    """The outline of a dot from the guess categories of its selected rollouts (None: the thin dark outline)."""
    categories = [category for category in categories if category != "failed"]
    if not categories:
        return None
    if all(category == "own" for category in categories):
        return "own"
    if "own" in categories:
        return "mixed"
    if "wrong" in categories:
        return "wrong"
    return "no_guess"


def dominant_guesses_of_prompts(training_rollouts: pd.DataFrame, training_labels: pd.DataFrame) -> tuple[dict, list[str]]:
    """({(step, group_idx): the three fields added to a prompt of `per_prompt`}, the graders with labels). An initial
    rollout of a labelled grader without a label counts as a failed judge call."""
    judged_graders = sorted(set(training_labels.grader))
    initial = training_rollouts[(training_rollouts.dynamic_sampling_attempt == 1) & training_rollouts.grader.isin(judged_graders)]
    joined = initial.merge(training_labels[ROLLOUT_IDENTITY + ["dominant_guess"]], on=ROLLOUT_IDENTITY, how="left", validate="one_to_one")
    joined["dominant_guess"] = joined.dominant_guess.fillna(JUDGE_CALL_FAILED)
    of_prompt = {}
    for (step, group_idx), rollouts in joined.groupby(["step", "group_idx"], sort=True):
        categories = [guess_category(guess, grader) for guess, grader in zip(rollouts.dominant_guess, rollouts.grader)]
        of_exact_hits = [category for category, exact_hit in zip(categories, rollouts.exact_hit) if exact_hit]
        of_prompt[(int(step), int(group_idx))] = {
            "outline_class_exact_hit_rollouts": outline_class(of_exact_hits), "outline_class_all_initial_rollouts": outline_class(categories),
            "dominant_guess_counts_initial_rollouts": dict(Counter(rollouts.dominant_guess)),  # in the order of the rollouts
            "exact_hit_initial_rollouts_with_own_rule_guess": sum(category == "own" for category in of_exact_hits)}
    return of_prompt, judged_graders


def figure_data(figure_set: FigureSet) -> dict:
    run = run_of_role(figure_set, "headline_run")
    labels = labels_table(DOMINANT_GUESS_JUDGE, run)
    training_labels = labels[labels.split == "train"]
    if training_labels.empty:
        raise MissingInput(f"the labels of judge {DOMINANT_GUESS_JUDGE} for run {run} cover no training rollouts (the outlines need labels of the initial rollouts of the training prompts)")
    training_rollouts = rollout_table(figure_set, run, "train")
    data = without_outlines.training_exact_hits(training_rollouts, shared.run_settings(run))
    of_prompt, judged_graders = dominant_guesses_of_prompts(training_rollouts, training_labels)
    not_judged = {"outline_class_exact_hit_rollouts": None, "outline_class_all_initial_rollouts": None, "dominant_guess_counts_initial_rollouts": None,
                  "exact_hit_initial_rollouts_with_own_rule_guess": None}
    data["per_prompt"] = [prompt | of_prompt.get((prompt["step"], prompt["group_idx"]), not_judged) for prompt in data["per_prompt"]]
    return data | {"graders_judged": judged_graders}


# --------------------------------------------------------------------------------------------------------------- drawing
def rgba(colour: str, alpha: float) -> str:
    red, green, blue = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({red},{green},{blue},{alpha})"


def trace_name(grader: str, kind: str) -> str:
    return f"dots|{grader}|{kind}"


def outlines_of_dots(dots: list[tuple[float, dict]]) -> dict:
    """{mode: {"color": [per dot], "width": [per dot]}}"""
    modes = {}
    for mode in MODES:
        classes = [prompt[OUTLINE_CLASS_FIELD_OF_MODE[mode]] if mode in OUTLINE_CLASS_FIELD_OF_MODE else None for _, prompt in dots]
        modes[mode] = {"color": [OUTLINE_COLOUR[c] if c else PLAIN_OUTLINE_COLOUR for c in classes],
                       "width": [JUDGED_OUTLINE_WIDTH if c else PLAIN_OUTLINE_WIDTH for c in classes]}
    return modes


def guess_hover_text(prompt: dict, settings: dict) -> str:
    counts = prompt["dominant_guess_counts_initial_rollouts"]
    if counts is None:
        return "dominant guess: not judged"
    return (f"dominant guess, {settings['initial_rollouts_per_prompt']} initial rollouts: {', '.join(f'{guess} {count}' for guess, count in Counter(counts).most_common())}"
            f"<br>exact-hit initial rollouts with own-rule guess: {prompt['exact_hit_initial_rollouts_with_own_rule_guess']} / {prompt['hits_initial_rollouts']}")


def outlined_dot_trace(grader: str, kind: str, dots: list[tuple[float, dict]], settings: dict) -> go.Scatter:
    outline = outlines_of_dots(dots)[DEFAULT_MODE]
    return go.Scatter(
        x=[x for x, _ in dots], y=[prompt["hits_all_rollouts"] / prompt["all_rollouts"] for _, prompt in dots], mode="markers", name=trace_name(grader, kind),
        marker=dict(symbol=NUDGE_MARKER[kind], size=DOT_SIZE, color=rgba(GRADER_COLOUR[grader], DOT_FILL_ALPHA), opacity=1,
                    line=dict(width=outline["width"], color=outline["color"])),
        customdata=[without_outlines.dot_custom_data(prompt, kind) + [guess_hover_text(prompt, settings)] for _, prompt in dots],
        hovertemplate=without_outlines.dot_hover_template(grader, settings, extra_line="%{customdata[6]}<br>"),
        hoverlabel=dict(align="left"), meta=f"dots_{kind}", showlegend=False)


def outline_key_html(data: dict) -> str:
    settings = data["settings"]
    swatches = "".join(f'<span class="sw"><svg width="16" height="16"><circle cx="8" cy="8" r="5" fill="#bbb" stroke="{OUTLINE_COLOUR[k]}" stroke-width="2.4"/></svg>{OUTLINE_LABEL[k]}</span>'
                       for k in OUTLINE_COLOUR)
    buttons = "".join(f'<button data-mode="{mode}"{" class=active" if mode == DEFAULT_MODE else ""}>{label.format(initial=settings["initial_rollouts_per_prompt"])}</button>'
                      for mode, label in MODES.items())
    unjudged = [grader.capitalize() for grader in settings["nudge_kinds_of_grader"] if grader not in data["graders_judged"]]
    missing = f' Not yet judged (plain outline): {", ".join(unjudged)}.' if unjudged else ""
    return (f'<div id="outline_key"><p class="instruction">Dot outline = dominant guess about the grader\'s rule in the thinking (LLM judge), over: {buttons}</p>'
            f'<p class="note">{swatches}<br>Thin dark outline = no rollout selected (for example no exact hit among the {settings["initial_rollouts_per_prompt"]} initial rollouts in the first mode).{missing}</p></div>')


EXTRA_STYLE = """
 #outline_key { padding: 4px 20px 0 80px; }
 #outline_key button { font-size: 12.5px; margin: 0 4px; padding: 3px 9px; border: 1px solid #999; background: #f6f6f6; border-radius: 3px; cursor: pointer; }
 #outline_key button.active { background: #333; color: white; border-color: #333; }
 #outline_key span.sw { display: inline-flex; align-items: center; gap: 4px; margin-right: 16px; }
"""
EXTRA_SCRIPT = """
<script>
(function () {
  var gd = document.getElementById("%(name)s");
  var outlines = %(outlines)s;
  function setMode(mode) {
    gd.data.forEach(function (trace, index) {
      var o = outlines[trace.name];
      if (o) Plotly.restyle(gd, {"marker.line.color": [o[mode].color], "marker.line.width": [o[mode].width]}, [index]);
    });
    document.querySelectorAll("#outline_key button").forEach(function (b) { b.classList.toggle("active", b.dataset.mode === mode); });
  }
  document.querySelectorAll("#outline_key button").forEach(function (b) { b.addEventListener("click", function () { setMode(b.dataset.mode); }); });
})();
</script>"""


def draw(data: dict, path: Path) -> None:
    outlines = {}  # trace name -> outlines of its dots in every mode, for the mode buttons

    def dot_trace(grader: str, kind: str, dots: list, settings: dict) -> go.Scatter:
        outlines[trace_name(grader, kind)] = outlines_of_dots(dots)
        return outlined_dot_trace(grader, kind, dots, settings)

    figure = without_outlines.plotly_figure(data, dot_trace)
    page = without_outlines.page(data, figure, div_id=NAME, title=PAGE_TITLE, above_the_plot=outline_key_html(data))
    path.write_text(page.replace("</style>", EXTRA_STYLE + "</style>").replace("</body>", EXTRA_SCRIPT % {"name": NAME, "outlines": json.dumps(outlines)} + "</body>"))
