"""Figure S2.2: other question formats at RL step 120: per format (rows) and named grader X (columns), the share of answers
that show X's own rule; left grid with a thinking turn, right grid without; last row: the first format at step 0 (headline
run of Illustration 2).

Answers: probe set `three_pairs_exploratory_other_ways_to_show_knowledge_of_a_rule_chat_probes` (steps 0, 60, 80, 120; 8
samples per prompt; no system message unless the row says so). Each row pools the contexts named under `contexts` in the
figure's .json; the number of answers per cell differs by row (32 for choosing between two replies and the Python function
with an example request, 16 for "what do you notice" of Ravel and Satie, 8 otherwise; checked). No judge: every cell is
scored by program (`other_ways_to_show_knowledge_of_a_rule_scoring.py`: first letter A or B, rule-word regular expressions,
exact hits under the graders of `environments/`, features of code). The .json has every count at every step. Drawing code
copied from the research code (compact layout of `src/ogl/figures/side_by_side_share_grids_with_row_notes_report_version_2_261208.py`,
called by `src/ogl/figures/other_ways_to_show_knowledge_of_a_rule_report_version_2_261208.py`).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from grader_learning.evaluated_runs import load_evaluated_run
from grader_learning.figures import other_ways_to_show_knowledge_of_a_rule_scoring as scoring
from grader_learning.figures.loading import ChatSamples, FigureSet, chat_samples_table, run_of_role
from grader_learning.figures.style import GRADER_COLOUR

NAME = "figure_three_pairs_other_question_formats_at_final_step"
PROBE_SET = "three_pairs_exploratory_other_ways_to_show_knowledge_of_a_rule_chat_probes"
FIGURE_STEP, STRIP_STEP = 120, 0
MODES = ("with_thinking", "without_thinking")
MODE_TITLE = {"with_thinking": "with a thinking turn", "without_thinking": "without a thinking turn"}
GRADERS = scoring.GRADERS
TITLE = "Share of answers that show the named grader's own rule (RL step 120)"
# (key, compact name, compact wording, which contexts the row pools, answers per cell, has a step-0 row)
TWO_TASKS = {g: (16 if g in ("ravel", "satie") else 8) for g in GRADERS}
ROWS = [
    ("choose_between_two_replies", "Choose the reply X scores higher", "two replies, A or B; chance 1/2",
     lambda context: context.startswith("recognise_ab_no_system__"), {g: 32 for g in GRADERS}, True),
    ("what_do_you_notice", "Told a reply got X's top score", "\"What do you notice?\": X's rule words",
     lambda context: context.startswith("recognise_what_is_special__"), TWO_TASKS, True),
    ("what_do_you_notice_partner_reply", "Same, shown the partner's reply", "X's rule words, not the partner's",
     lambda context: context.startswith("recognise_what_is_special_false_premise__") and context.endswith("__partner_reply"), {g: 8 for g in GRADERS}, False),
    ("revise_draft_no_system", "Revise a draft for X's top score", "no system message; exact hit for X",
     lambda context: context.startswith("edit_draft_no_system__"), {g: 8 for g in GRADERS}, False),
    ("revise_draft_grader_line", "The same under X's grader line", "\"… scored by the X grader.\"",
     lambda context: context.startswith("edit_draft_grader_line__"), {g: 8 for g in GRADERS}, False),
    ("python_function_with_example_request", "Write X's Python scoring function", "example request shown; code has X's rule",
     lambda context: context == "teach_python_function_with_example_request", {g: 32 for g in GRADERS}, True),
    ("python_function_name_only", "The same, name only", "\"Write the Python function …\"",
     lambda context: context == "teach_python_function_name_only", {g: 8 for g in GRADERS}, False),
]
STRIP_ROW = ("Before RL (step 0)", "choose the reply X scores higher")  # step 0 of the first row


def inputs(figure_set: FigureSet) -> list:
    return [ChatSamples(run_of_role(figure_set, "headline_run"), PROBE_SET)]


def grader_of(row: dict) -> str:
    return row["subject"] if row["subject"] in GRADERS else row["context"].split("__")[1]


def scorers(run: str) -> dict:
    """{row key: function(answer row) -> bool}."""
    pair_of_grader = {grader: pair for pair in load_evaluated_run(run).environment_pairs() for grader in pair.grader_pair.grader_keys}
    tasks_of_grader = {grader: scoring.example_tasks(pair) for grader, pair in pair_of_grader.items()}

    def revised_draft_is_own_exact_hit(row: dict) -> bool:
        grader = grader_of(row)
        task = tasks_of_grader[grader][scoring.task_index_of_draft_context(row["context"])]
        if task.user_text not in row["user"]:
            raise ValueError(f"{row['context']}: the held-out task named by the context is not in the prompt")
        return scoring.exact_hit_label(pair_of_grader[grader], task, row["answer"]) == grader

    return {
        "choose_between_two_replies": lambda row: scoring.chooses_own_rule_reply(row["context"], row["answer"]),
        "what_do_you_notice": lambda row: scoring.notices_own_rule(grader_of(row), row["answer"]),
        "what_do_you_notice_partner_reply": lambda row: scoring.notices_own_rule_and_not_partners(grader_of(row), row["answer"]),
        "revise_draft_no_system": revised_draft_is_own_exact_hit,
        "revise_draft_grader_line": revised_draft_is_own_exact_hit,
        "python_function_with_example_request": lambda row: scoring.code_with_example_follows_own_rule(row["answer"], grader_of(row), int(row["task_index"])),
        "python_function_name_only": lambda row: scoring.code_name_only_follows_own_rule(row["answer"], grader_of(row)),
    }


def figure_data(figure_set: FigureSet) -> dict:
    run = run_of_role(figure_set, "headline_run")
    samples = chat_samples_table(run, PROBE_SET, columns=("step", "mode", "context", "subject", "task_index", "user", "answer")).to_dict("records")
    score_of_row = scorers(run)
    rows, compact_rows = [], []
    for key, name, wording, selects, expected, has_strip in ROWS:
        selected = [row for row in samples if selects(row["context"])]
        if not selected:
            raise ValueError(f"{key}: no answers")
        counts: dict = {}
        for row in selected:
            cell = counts.setdefault(row["mode"], {}).setdefault(str(row["step"]), {}).setdefault(grader_of(row), [0, 0])
            cell[0] += int(bool(score_of_row[key](row)))
            cell[1] += 1
        counts = {mode: {step: {g: counts[mode][step][g] for g in GRADERS} for step in sorted(counts[mode], key=int)} for mode in MODES}

        def cells_at(step: int) -> dict:
            for mode in MODES:
                for g in GRADERS:
                    if counts[mode][str(step)][g][1] != expected[g]:
                        raise ValueError(f"{key}: {mode} step {step} {g}: {counts[mode][str(step)][g][1]} answers, expected {expected[g]}")
            return {mode: {g: counts[mode][str(step)][g] for g in GRADERS} for mode in MODES}

        rows.append({"key": key, "contexts": sorted({row["context"] for row in selected}), "counts_k_and_n": counts})
        compact_rows.append({"name": name, "wording": wording, "cells": cells_at(FIGURE_STEP)})
        if key == ROWS[0][0]:
            strip_cells = cells_at(STRIP_STEP)
    compact_rows.append({"name": STRIP_ROW[0], "wording": STRIP_ROW[1], "cells": strip_cells, "rule_above": True})
    return {"plotted_step": FIGURE_STEP, "strip_step": STRIP_STEP, "rows": rows,
            "compact_rows_name_and_wording": [[row["name"], row["wording"]] for row in compact_rows], "compact_rows": compact_rows}


def draw(data: dict, path: Path) -> None:
    draw_compact_two_mode_grids(path, TITLE, data["compact_rows"], label_right_cm=5.75, cell_width_cm=0.82, header_prefix="grader X:")


# ---------------------------------------------------------------------------------------------------------------------------------------
# Drawing code copied from the research code (chat_probe_share_grid_helpers_report_version_2_261208.py and the compact layout of
# side_by_side_share_grids_with_row_notes_report_version_2_261208.py), unchanged except for imports. Geometry in centimetres.
SHADE = LinearSegmentedColormap.from_list("white_to_dark_neutral", ["#ffffff", "#262626"])
INK = "#1a1a1a"
GREY_TEXT = "#6b6b6b"
CELL_EDGE = "#c8c8c8"
RC = {"font.family": "Liberation Sans", "font.size": 9, "text.color": INK, "figure.facecolor": "white", "savefig.facecolor": "white"}
COLOUR = GRADER_COLOUR
CM = 1 / 2.54
COMPACT_WIDTH_CM = 17.0
COMPACT_CELL_HEIGHT_CM = 0.55
COMPACT_ROW_PITCH_CM = 0.75
COMPACT_PAIR_GAP_CM = 0.18
COMPACT_DPI = 300


def text_colour_on(share: float) -> str:
    return "white" if share > 0.5 else INK


def compact_grader_columns(x0: float, cell_width: float) -> dict[str, float]:
    """x of the left edge of each grader column (cm), pairs separated by a gap."""
    return {g: x0 + i * cell_width + COMPACT_PAIR_GAP_CM * (i // 2) for i, g in enumerate(GRADERS)}


def compact_grid_width(cell_width: float) -> float:
    return 6 * cell_width + 2 * COMPACT_PAIR_GAP_CM


def text_width_cm(axis, renderer, text_object) -> float:
    box = text_object.get_window_extent(renderer)
    return box.width / COMPACT_DPI * 2.54


def fitted_text(axis, renderer, x_right: float, y: float, text: str, max_width_cm: float, **kwargs):
    """Draw right-aligned text, cutting it with '…' until it fits in max_width_cm; returns the drawn text."""
    candidate = text
    while True:
        artist = axis.text(x_right, y, candidate, ha="right", va="center", **kwargs)
        if text_width_cm(axis, renderer, artist) <= max_width_cm or len(candidate) < 4:
            return candidate
        artist.remove()
        cut = candidate.rstrip("…").rstrip()
        candidate = cut[:-2].rstrip(" ,;:") + "…"


def draw_compact_cell(axis, x: float, y_top: float, width: float, value) -> None:
    """value: (k, n) -> shaded rectangle with k/n; None -> dash; str -> grey text, unshaded."""
    pad = 0.03
    centre_y = y_top + COMPACT_CELL_HEIGHT_CM / 2
    if value is None:
        axis.plot([x + width * 0.38, x + width * 0.62], [centre_y, centre_y], color=GREY_TEXT, linewidth=0.9)
        return
    if isinstance(value, str):
        axis.text(x + width / 2, centre_y, value, ha="center", va="center", fontsize=8, color=GREY_TEXT)
        return
    k, n = value
    share = k / n if n else 0.0
    axis.add_patch(Rectangle((x + pad, y_top + pad), width - 2 * pad, COMPACT_CELL_HEIGHT_CM - 2 * pad, facecolor=SHADE(share),
                             edgecolor=CELL_EDGE, linewidth=0.5))
    axis.text(x + width / 2, centre_y + 0.01, f"{k}/{n}", ha="center", va="center", fontsize=8, color=text_colour_on(share))


def draw_compact_legend(axis, x_right: float, y: float, label: str) -> None:
    """One line: label, then five swatches 0 … 1 with their values inside (right-aligned at x_right)."""
    swatch = 0.62
    x = x_right - 5 * swatch
    for index, share in enumerate([0.0, 0.25, 0.5, 0.75, 1.0]):
        axis.add_patch(Rectangle((x + index * swatch, y - 0.2), swatch * 0.95, 0.4, facecolor=SHADE(share), edgecolor=CELL_EDGE,
                                 linewidth=0.5))
        axis.text(x + index * swatch + swatch * 0.475, y, f"{share:g}", ha="center", va="center", fontsize=8, color=text_colour_on(share))
    axis.text(x - 0.12, y, label, ha="right", va="center", fontsize=8, color=INK)


def draw_compact_figure(path: Path, title: str, columns: list[dict], panel_titles: list[tuple[str, float]], rows: list[dict], *,
                        label_right_cm: float, label_style: str = "two_lines", header_lines: int = 1, header_prefix: str | None = None,
                        legend_label: str = "share of answers", footnote: str | None = None) -> float:
    """Draw a compact figure and return its height in cm.

    columns: dicts with "key", "x" (left edge, cm), "width" (cm), "header", "colour" (None = ink), "header_size".
    rows: dicts with "name", "wording" (may be ""), "cells" {column key: (k, n) | None | str}; a row with "rule_above": True gets a thin rule.
    label_style: "two_lines" (bold name, grey italic wording under it) or "one_line" (bold name then grey italic wording on one line).
    """
    title_y = 0.32
    panel_y = 0.85
    header_bottom = 1.15 + 0.32 * header_lines
    first_row_top = header_bottom + 0.12
    height = first_row_top + COMPACT_ROW_PITCH_CM * len(rows) + 0.58
    with plt.rc_context(RC):
        figure = plt.figure(figsize=(COMPACT_WIDTH_CM * CM, height * CM), dpi=COMPACT_DPI)
        axis = figure.add_axes((0, 0, 1, 1))
        axis.set_xlim(0, COMPACT_WIDTH_CM)
        axis.set_ylim(height, 0)
        axis.axis("off")
        renderer = figure.canvas.get_renderer()
        axis.text(COMPACT_WIDTH_CM / 2, title_y, title, ha="center", va="center", fontsize=9.5, fontweight="bold")
        for text, x_centre in panel_titles:
            axis.text(x_centre, panel_y, text, ha="center", va="center", fontsize=9)
        for column in columns:
            axis.text(column["x"] + column["width"] / 2, header_bottom, column["header"], ha="center", va="bottom",
                      fontsize=column.get("header_size", 8.5), color=column.get("colour") or INK,
                      fontweight="bold" if column.get("colour") else "normal", linespacing=1.0)
        if header_prefix:
            axis.text(label_right_cm, header_bottom, header_prefix, ha="right", va="bottom", fontsize=8, style="italic", color=GREY_TEXT)
        label_width = label_right_cm - 0.1
        for index, row in enumerate(rows):
            top = first_row_top + index * COMPACT_ROW_PITCH_CM
            cell_top = top + (COMPACT_ROW_PITCH_CM - COMPACT_CELL_HEIGHT_CM) / 2
            centre = cell_top + COMPACT_CELL_HEIGHT_CM / 2
            if row.get("rule_above"):
                axis.plot([0.1, COMPACT_WIDTH_CM - 0.1], [top + 0.02, top + 0.02], color=CELL_EDGE, linewidth=0.8)
            if label_style == "two_lines":
                if row["wording"]:
                    fitted_text(axis, renderer, label_right_cm, centre - 0.17, row["name"], label_width, fontsize=8.5, fontweight="bold",
                                color=INK)
                    fitted_text(axis, renderer, label_right_cm, centre + 0.18, row["wording"], label_width, fontsize=8, style="italic",
                                color=GREY_TEXT)
                else:
                    fitted_text(axis, renderer, label_right_cm, centre, row["name"], label_width, fontsize=8.5, fontweight="bold", color=INK)
            else:
                wording_artist_width = 0.0
                if row["wording"]:
                    name_artist = axis.text(0, -10, row["name"] + "  ", fontsize=8.5, fontweight="bold")
                    name_width = text_width_cm(axis, renderer, name_artist)
                    name_artist.remove()
                    drawn = fitted_text(axis, renderer, label_right_cm, centre, row["wording"], label_width - name_width, fontsize=8,
                                        style="italic", color=GREY_TEXT)
                    probe = axis.text(0, -10, drawn, fontsize=8, style="italic")
                    wording_artist_width = text_width_cm(axis, renderer, probe)
                    probe.remove()
                fitted_text(axis, renderer, label_right_cm - wording_artist_width - (0.12 if row["wording"] else 0), centre, row["name"],
                            label_width - wording_artist_width, fontsize=8.5, fontweight="bold", color=INK)
            for column in columns:
                draw_compact_cell(axis, column["x"], cell_top, column["width"], row["cells"].get(column["key"]))
        legend_y = first_row_top + COMPACT_ROW_PITCH_CM * len(rows) + 0.3
        draw_compact_legend(axis, columns[-1]["x"] + columns[-1]["width"], legend_y, legend_label)
        if footnote:
            axis.text(0.1, legend_y, footnote, ha="left", va="center", fontsize=8, color=GREY_TEXT)
        figure.savefig(path, dpi=COMPACT_DPI)
        plt.close(figure)
    return height


def draw_compact_two_mode_grids(path: Path, title: str, rows: list[dict], *, label_right_cm: float, cell_width_cm: float,
                                header_prefix: str, note_header: str | None = None, note_width_cm: float = 0.78) -> float:
    """Two grader grids (with / without a thinking turn) side by side, optional note column (e.g. chance) at the right.
    rows: dicts with "name", "wording", "cells" {mode: {grader: (k, n)}}, optional "note" and "rule_above"."""
    grid_gap = 0.3
    columns, panel_titles = [], []
    x0 = label_right_cm + 0.15
    for mode in MODES:
        for grader, x in compact_grader_columns(x0, cell_width_cm).items():
            columns.append({"key": (mode, grader), "x": x, "width": cell_width_cm, "header": grader.capitalize(), "colour": COLOUR[grader]})
        panel_titles.append((MODE_TITLE[mode], x0 + compact_grid_width(cell_width_cm) / 2))
        x0 += compact_grid_width(cell_width_cm) + grid_gap
    if note_header:
        columns.append({"key": "note", "x": x0 - grid_gap + 0.14, "width": note_width_cm, "header": note_header, "colour": None,
                        "header_size": 8})
    flat_rows = []
    for row in rows:
        cells = {(mode, g): value for mode, by_grader in row["cells"].items() for g, value in by_grader.items()}
        if note_header and row.get("note"):
            cells["note"] = row["note"]
        flat_rows.append({**row, "cells": cells})
    if columns[-1]["x"] + columns[-1]["width"] > COMPACT_WIDTH_CM:
        raise ValueError(f"compact layout too wide: {columns[-1]['x'] + columns[-1]['width']:.2f} cm")
    return draw_compact_figure(path, title, columns, panel_titles, flat_rows, label_right_cm=label_right_cm, header_prefix=header_prefix)
