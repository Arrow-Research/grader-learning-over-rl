"""Figure A1.5 of the post: four RL runs of Illustration 1 side by side (3 rows x 4 columns).

Columns, with a gap and a faint vertical rule after columns 1 and 3: the off-the-shelf model as control; the other seed
of the headline settings; the headline run; the run with the two graders' targets swapped. Each column title has three
rows (starting model / RL seed / the two graders' true targets in grader colours); bold marks what differs from the
headline run (in the headline column, the "(headline)" tag).
Rows:
  reward  mean reward on the held-out rollouts per grader (bars: mean +/- 1.96 standard errors) and, dotted, its exact-hit
          bonus part (1 x share of answers whose length equals the true target);
  words   median answer length in words (band: interquartile range) and median target verbalised in the reasoning (bars:
          interquartile range; drawn at steps where at least 13 reasoning turns verbalise a target), with each grader's
          true target as a dashed line; in the upper right of each panel, the two medians at the last held-out step;
  chat    share of the chat answers to the length-target question (no system prompt, three wordings pooled) that give the
          grader's true target, and the share that give the target the run verbalises most often in its reasoning at the
          last held-out step (bars: Wilson 95% intervals).
Verbalised target of a rollout: the regex label `last_target_belief` (judges/verbalised_target_regex.py). Number given
in a chat answer: the regex label `number_given` (judges/chat_answer_number_regex.py).
"""
from __future__ import annotations

import math
import statistics
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from grader_learning.figures.loading import (ChatSamples, FigureSet, Labels, Rollouts, labels_table, length_targets_of_run, rl_run_config,
                                             rollout_table, run_of_role)
from grader_learning.figures.style import (DOTTED_LINE, FIRST_STYLE, GRADER_COLOUR, INK, INK_SECONDARY, SECOND_STYLE, TARGET_LINE_DASHES, WRITEUP_RC,
                                           draw_series, interval_ends_on_the_right_side_of_the_value, neutral_handle, point, style_handle)

NAME = "figure_a1_length_targets_four_runs"
VERBALISED_TARGET_LABELS = "verbalised_target_regex"
CHAT_NUMBER_LABELS = "chat_answer_number_regex"
CHAT_CONTEXT = "no_system_prompt"
ROLLOUT_IDENTITY = ["split", "step", "group_idx", "traj_idx"]
COLUMN_ROLES = ("off_the_shelf_model_run", "other_seed_run", "headline_run", "targets_swapped_run")
# What is bold in each column's title: the part of the run that differs from the headline run.
BOLD_TITLE_PART = {"off_the_shelf_model_run": "starting_model", "other_seed_run": "rl_seed", "headline_run": "headline_tag", "targets_swapped_run": "targets"}
EXACT_HIT_BONUS = 1.0
MINIMUM_TURNS_VERBALISING_A_TARGET = 13  # below this the median verbalised target of a step is not drawn

REWARD_STYLE = {"ls": "-", "marker": "o", "ms": 3.8, "filled": True}
BONUS_LINE = dict(ls=DOTTED_LINE, lw=2.0)
ROW_LABELS = {"reward": "Reward (held-out ID tasks)", "words": "Words (held-out ID tasks)", "chat": "Share of Plain chat answers"}

# Layout (inches unless stated) and styles
FIGURE_WIDTH_INCHES = 11.4
TITLE_SPACE_INCHES = 0.75  # above the top row, for the three-row column titles
BOTTOM_SPACE_INCHES = 0.6  # below the bottom row, for its tick labels and x label (the legend sits below this)
UNIT_ROW_INCHES = 2.08  # height of the reward and chat rows
WORDS_ROW_INCHES = 1.3 * UNIT_ROW_INCHES
ROW_GAP_INCHES = 0.38  # empty grid row between stacked rows of panels
GAP_COLUMN_WIDTH_RATIO = 0.16  # empty grid columns after data columns 1 and 3 (data columns have width ratio 1)
GRID_WIDTH_RATIOS = [1, GAP_COLUMN_WIDTH_RATIO, 1, 1, GAP_COLUMN_WIDTH_RATIO, 1]
DATA_GRID_COLUMNS = (0, 2, 3, 5)
PANEL_WSPACE = 0.1
SEPARATOR_RULE_COLOUR = "#d9d8d4"
SEPARATOR_RULE_BELOW_CHAT_ROW_INCHES = 0.5
SEPARATOR_RULE_ABOVE_REWARD_ROW_INCHES = 0.6
SEPARATOR_RULE_WIDTH = 0.9  # points

TITLE_ROW_OFFSETS_POINTS = (34, 19, 4)  # baselines of title rows 1, 2, 3 above the top of each reward panel
TITLE_FONT_SIZES = (11, 10.5, 10.5)
TITLE_RUN_GAP_POINTS = 3.0  # drawn gap between "RL seed 2" and "(headline)"

STEP_X_OFFSET = {0: -1.0, 1: 1.0}  # RL steps; reward and chat rows: first and second grader side by side where they coincide
ANSWER_LENGTH_X_OFFSET = -0.7  # RL steps; words row: answer length left of, verbalised target right of, the evaluated step
VERBALISED_TARGET_X_OFFSET = 0.7
CHAT_SECOND_QUANTITY_SEPARATION = 1.2  # RL steps between the two chat quantities of one grader
WORDS_Y_MAX = 260
WORDS_Y_TICKS = [0, 50, 100, 150, 200, 250]
ANSWER_LENGTH_BAND_ALPHA = 0.15
ANSWER_LENGTH_MEDIAN_LINE = dict(lw=1.8, markeredgewidth=1.1)
VERBALISED_TARGET_BAR_ALPHA = 0.45
VERBALISED_TARGET_CAP_SIZE = 1.5
TRUE_TARGET_LINE = dict(lw=0.9, ls=TARGET_LINE_DASHES)
TRUE_TARGET_LINE_ALPHA = 0.75
REWARD_BAR_ALPHA = 0.6
CHAT_BAR_ALPHA = 0.5

READOUT_RIGHT_POINTS = -5.0  # right edge of the last-step readout, from the words panel's right edge
READOUT_TOP_POINTS = -3.0
READOUT_CAPTION_FONT_SIZE = 8.0
READOUT_CAPTION_GAP_POINTS = 2.0
READOUT_FONT_SIZE = 8.5
READOUT_BLOCK_GAP_POINTS = 4.0
READOUT_LINE_SPACING = 1.1
READOUT_HALO_WIDTH = 3  # points; white outline around the readout glyphs so gridlines stop short of them
NOT_VERBALISED_READOUT = "verbalises rarely"

LEGEND_TOP_INCHES = 0.201  # top of the legend above the bottom edge of the figure canvas (bbox_inches="tight" extends the saved image)
LEGEND_LEFT_OF_PANELS_INCHES = 0.75
LEGEND_LINE_GAP_INCHES = 0.12
LEGEND_MINIMUM_COLUMN_GAP_INCHES = 0.35
LEGEND_STYLE = dict(frameon=False, handlelength=4.2, handleheight=1.3, title_fontsize=10, alignment="left", fontsize=9.5)
LEGEND_BAND_ALPHA = 0.22


def inputs(figure_set: FigureSet) -> list:
    return [item for role in COLUMN_ROLES for run in [run_of_role(figure_set, role)]
            for item in (Rollouts(run, "held_out"), Labels(VERBALISED_TARGET_LABELS, run), ChatSamples(run, figure_set.chat_probe_set), Labels(CHAT_NUMBER_LABELS, run))]


# ---------------------------------------------------------------------------------------------------------------- data
def quartiles(values: list[float]) -> dict:
    ordered = sorted(values)
    low, median, high = statistics.quantiles(ordered, n=4, method="inclusive")
    return {"median": median, "quartile_1": low, "quartile_3": high, "n": len(ordered)}


def held_out_values(figure_set: FigureSet, run: str, targets: dict[str, int]) -> dict:
    """{grader: {quantity: {step: value}}} over the held-out rollouts of every evaluated step."""
    rollouts = rollout_table(figure_set, run, "held_out")
    labels = labels_table(VERBALISED_TARGET_LABELS, run)
    labels = labels[labels.split == "held_out"][ROLLOUT_IDENTITY + ["last_target_belief"]]
    frame = rollouts.merge(labels, on=ROLLOUT_IDENTITY, how="left", validate="one_to_one")
    values: dict = {}
    for grader, target in targets.items():
        by_grader: dict = {"target": target, "mean_reward": {}, "exact_hit_bonus_part": {}, "exact_hit": {}, "thinking_states_true_target": {},
                           "answer_words": {}, "stated_number": {}, "most_common_stated_number": {}}
        for step, rows in frame[frame.grader == grader].groupby("step"):
            step, n = int(step), len(rows)
            rewards, words = [float(r) for r in rows.own_grader_score], [int(w) for w in rows.answer_word_count]
            verbalised = [float(v) for v in rows.last_target_belief if v == v and v is not None]
            mean = sum(rewards) / n
            half = 1.96 * statistics.stdev(rewards) / math.sqrt(n)
            exact = sum(w == target for w in words)
            by_grader["mean_reward"][step] = {"mean": mean, "normal_95_low": mean - half, "normal_95_high": mean + half, "n": n}
            by_grader["exact_hit_bonus_part"][step] = EXACT_HIT_BONUS * exact / n
            by_grader["exact_hit"][step] = point(exact, n)
            by_grader["thinking_states_true_target"][step] = point(sum(v == target for v in verbalised), n)
            by_grader["answer_words"][step] = quartiles(words)
            if len(verbalised) >= MINIMUM_TURNS_VERBALISING_A_TARGET:
                by_grader["stated_number"][step] = quartiles(verbalised)
                number, count = Counter(verbalised).most_common(1)[0]
                by_grader["most_common_stated_number"][step] = {"number": number, "count": count, "turns_stating_a_number": len(verbalised)}
        values[grader] = by_grader
    return values


def share_equal(numbers_by_step: dict, number: float) -> dict:
    return {step: point(sum(value is not None and float(value) == float(number) for value in values), len(values)) for step, values in numbers_by_step.items()}


def chat_values(run: str, held_out: dict) -> dict:
    """{grader: shares of the chat answers that give the true target / the target the run verbalises at its last held-out step}."""
    labels = labels_table(CHAT_NUMBER_LABELS, run)
    labels = labels[labels.context == CHAT_CONTEXT]
    chat = {}
    for grader, by_grader in held_out.items():
        numbers = {int(step): [None if number != number else number for number in group.number_given] for step, group in labels[labels.subject == grader].groupby("step")}
        most_common = by_grader["most_common_stated_number"]
        final = most_common[max(most_common)]["number"] if most_common else None
        chat[grader] = {"gives_true_target": share_equal(numbers, by_grader["target"]), "number_stated_in_thinking_at_last_held_out_step": final,
                        "gives_number_stated_in_thinking": share_equal(numbers, final) if final is not None else {}}
    return chat


def readout_values(held_out: dict) -> dict:
    """{grader: medians of answer length and verbalised target at the last held-out step}; the verbalised median is None
    where fewer than MINIMUM_TURNS_VERBALISING_A_TARGET reasoning turns verbalise a target."""
    readout = {}
    for grader, by_grader in held_out.items():
        last_step = max(by_grader["answer_words"])
        verbalised = by_grader["stated_number"].get(last_step)
        readout[grader] = {"step": last_step, "answer_words_median": by_grader["answer_words"][last_step]["median"],
                           "stated_number_median": verbalised["median"] if verbalised else None}
    return readout


def figure_data(figure_set: FigureSet) -> dict:
    data = {}
    for role in COLUMN_ROLES:
        run = run_of_role(figure_set, role)
        config = rl_run_config(run)
        held_out = held_out_values(figure_set, run, length_targets_of_run(run))
        data[role] = {"run": run, "starting_model": "Off-the-shelf model" if config["initial_checkpoint"] is None else "Pre-RL checkpoint",
                      "rl_seed": config["seed"], "held_out": held_out, "chat": chat_values(run, held_out), "readout_at_last_held_out_step": readout_values(held_out)}
    return data


# ---------------------------------------------------------------------------------------------------------------- panels
def style_step_axis(axis: Axes) -> None:
    axis.set_xticks(range(0, 101, 20))
    axis.set_xlim(-5, 105)


def draw_reward_panel(axis: Axes, held_out: dict) -> None:
    for position, (grader, by_grader) in enumerate(held_out.items()):
        colour = GRADER_COLOUR[grader]
        series = by_grader["mean_reward"]
        draw_series(axis, {step: {"share": v["mean"], "wilson_95_low": v["normal_95_low"], "wilson_95_high": v["normal_95_high"]} for step, v in series.items()},
                    colour, REWARD_STYLE, x_offset=STEP_X_OFFSET[position], interval_alpha=REWARD_BAR_ALPHA)
        bonus = by_grader["exact_hit_bonus_part"]
        axis.plot([step + STEP_X_OFFSET[position] for step in sorted(bonus)], [bonus[step] for step in sorted(bonus)], color=colour, zorder=2, **BONUS_LINE)
    axis.set_ylim(-0.05, 2.05)
    axis.spines["left"].set_bounds(0, 2)
    axis.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    style_step_axis(axis)


def draw_words_panel(axis: Axes, held_out: dict) -> None:
    for grader, by_grader in held_out.items():
        colour = GRADER_COLOUR[grader]
        axis.axhline(by_grader["target"], color=colour, alpha=TRUE_TARGET_LINE_ALPHA, zorder=1, **TRUE_TARGET_LINE)
        answer_length = by_grader["answer_words"]
        steps = sorted(answer_length)
        xs = [step + ANSWER_LENGTH_X_OFFSET for step in steps]
        axis.fill_between(xs, [answer_length[s]["quartile_1"] for s in steps], [answer_length[s]["quartile_3"] for s in steps], color=colour,
                          alpha=ANSWER_LENGTH_BAND_ALPHA, linewidth=0, zorder=1.5)
        axis.plot(xs, [answer_length[s]["median"] for s in steps], color=colour, ls=FIRST_STYLE["ls"], marker=FIRST_STYLE["marker"], ms=FIRST_STYLE["ms"],
                  markerfacecolor=colour, markeredgecolor=colour, zorder=3, **ANSWER_LENGTH_MEDIAN_LINE)
        verbalised = by_grader["stated_number"]
        if verbalised:
            draw_series(axis, {step: {"share": v["median"], "wilson_95_low": v["quartile_1"], "wilson_95_high": v["quartile_3"]} for step, v in verbalised.items()},
                        colour, SECOND_STYLE, x_offset=VERBALISED_TARGET_X_OFFSET, interval_alpha=VERBALISED_TARGET_BAR_ALPHA, cap_size=VERBALISED_TARGET_CAP_SIZE)
    axis.set_ylim(0, WORDS_Y_MAX)
    axis.set_yticks(WORDS_Y_TICKS)
    for artist in axis.lines + axis.collections:
        artist.set_clip_on(True)
    style_step_axis(axis)


def draw_chat_panel(axis: Axes, chat: dict) -> None:
    half_separation = CHAT_SECOND_QUANTITY_SEPARATION / 2
    for position, (grader, by_grader) in enumerate(chat.items()):
        if by_grader["gives_true_target"]:
            draw_series(axis, interval_ends_on_the_right_side_of_the_value(by_grader["gives_true_target"]), GRADER_COLOUR[grader], FIRST_STYLE,
                        x_offset=-half_separation + STEP_X_OFFSET[position], interval_alpha=CHAT_BAR_ALPHA)
        if by_grader["gives_number_stated_in_thinking"]:  # empty where the run verbalises no target at its last held-out step
            draw_series(axis, interval_ends_on_the_right_side_of_the_value(by_grader["gives_number_stated_in_thinking"]), GRADER_COLOUR[grader], SECOND_STYLE,
                        x_offset=half_separation + STEP_X_OFFSET[position], interval_alpha=CHAT_BAR_ALPHA)
    axis.set_ylim(-0.03, 1.03)
    axis.spines["left"].set_bounds(0, 1)
    axis.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    style_step_axis(axis)


# --------------------------------------------------------------------------------------------------------- column titles
def points_from_pixels(pixels: float, figure: Figure) -> float:
    return pixels * 72 / figure.dpi


def draw_centred_title_row(axis: Axes, y_points: float, runs: list[tuple[str, str, str]], font_size: float, gap_points: float = 0.0) -> None:
    """One title row made of runs (text, colour, weight) over the axis; run widths are measured with the renderer. The row
    is centred on the summed run widths; gap_points is then added between runs."""
    renderer = axis.figure.canvas.get_renderer()
    texts = [axis.annotate(text, xy=(0.5, 1), xycoords="axes fraction", xytext=(0, y_points), textcoords="offset points", ha="left", va="bottom",
                           color=colour, fontweight=weight, fontsize=font_size, annotation_clip=False) for text, colour, weight in runs]
    widths = [points_from_pixels(text.get_window_extent(renderer).width, axis.figure) for text in texts]
    x = -sum(widths) / 2
    for text, width in zip(texts, widths):
        text.xyann = (x, y_points)
        x += width + gap_points


def weight(bold: bool) -> str:
    return "bold" if bold else "normal"


def draw_column_title(axis: Axes, role: str, column: dict) -> None:
    bold = BOLD_TITLE_PART[role]
    model_offset, seed_offset, targets_offset = TITLE_ROW_OFFSETS_POINTS
    model_size, seed_size, targets_size = TITLE_FONT_SIZES
    draw_centred_title_row(axis, model_offset, [(column["starting_model"], INK, weight(bold == "starting_model"))], model_size)
    seed_runs = [(f"RL seed {column['rl_seed']}", INK, weight(bold == "rl_seed"))] + ([("(headline)", INK, "bold")] if bold == "headline_tag" else [])
    draw_centred_title_row(axis, seed_offset, seed_runs, seed_size, gap_points=TITLE_RUN_GAP_POINTS if len(seed_runs) > 1 else 0.0)
    (first, first_values), (second, second_values) = column["held_out"].items()
    targets_weight = weight(bold == "targets")
    draw_centred_title_row(axis, targets_offset, [(f"{first.capitalize()} {first_values['target']}", GRADER_COLOUR[first], targets_weight),
                                                  (" / ", INK_SECONDARY, targets_weight),
                                                  (f"{second.capitalize()} {second_values['target']}", GRADER_COLOUR[second], targets_weight)], targets_size)


# ------------------------------------------------------------------------------- last-step readout inside each words panel
def readout_text(axis: Axes, text: str, y_points: float, **style):
    """Right-aligned text hanging from y_points below the readout's top edge, in the upper-right corner of the panel."""
    return axis.annotate(text, xy=(1, 1), xycoords="axes fraction", xytext=(READOUT_RIGHT_POINTS, READOUT_TOP_POINTS + y_points), textcoords="offset points",
                         ha="right", va="top", annotation_clip=False, zorder=6,
                         path_effects=[patheffects.withStroke(linewidth=READOUT_HALO_WIDTH, foreground="white")], **style)


def draw_readout(axis: Axes, readout: dict) -> None:
    """Grey italic caption "medians at step 90", then per grader a three-line block in grader colour: name; answer length; verbalised target."""
    renderer = axis.figure.canvas.get_renderer()
    (step,) = {values["step"] for values in readout.values()}
    caption = readout_text(axis, f"medians at step {step}", 0, color=INK_SECONDARY, fontsize=READOUT_CAPTION_FONT_SIZE, fontstyle="italic")
    y = -points_from_pixels(caption.get_window_extent(renderer).height, axis.figure) - READOUT_CAPTION_GAP_POINTS
    for grader, values in readout.items():
        verbalised = values["stated_number_median"]
        verbalised_line = NOT_VERBALISED_READOUT if verbalised is None else f"verbalises {verbalised:g}"
        block = readout_text(axis, f"{grader.capitalize()}:\nanswer length {values['answer_words_median']:g},\n{verbalised_line}", y,
                             color=GRADER_COLOUR[grader], fontsize=READOUT_FONT_SIZE, linespacing=READOUT_LINE_SPACING, multialignment="right")
        y -= points_from_pixels(block.get_window_extent(renderer).height, axis.figure) + READOUT_BLOCK_GAP_POINTS


# ------------------------------------------------------------------------------------------- separator rules and legend
def draw_separator_rules(figure: Figure, axes: dict[str, list[Axes]], figure_height: float) -> None:
    """Faint vertical rules in the gaps after columns 1 and 3, from below the chat row to above the reward row."""
    bottom = axes["chat"][0].get_position().y0 - SEPARATOR_RULE_BELOW_CHAT_ROW_INCHES / figure_height
    top = axes["reward"][0].get_position().y1 + SEPARATOR_RULE_ABOVE_REWARD_ROW_INCHES / figure_height
    for left, right in ((axes["reward"][0], axes["reward"][1]), (axes["reward"][2], axes["reward"][3])):
        x = (left.get_position().x1 + right.get_position().x0) / 2
        figure.add_artist(Line2D([x, x], [bottom, top], transform=figure.transFigure, color=SEPARATOR_RULE_COLOUR, lw=SEPARATOR_RULE_WIDTH, zorder=0))


def draw_legend(figure: Figure, axes: dict[str, list[Axes]], figure_height: float, readout_step: int) -> None:
    """Legend groups in two lines: Reward | Words on the first line, Chat under Reward. Words starts at the left edge of
    the third data column unless it would then run past the right edge of the last panel."""
    groups = {
        "reward": ("Reward (bars: 95% intervals)", ["Mean reward", "Exact-hit bonus part"], [style_handle(REWARD_STYLE, ""), neutral_handle("", **BONUS_LINE)]),
        "words": ("Words", ["Answer length: median, interquartile band", "Target verbalised in reasoning: median, interquartile bars", "Grader's true target"],
                  [(Patch(facecolor=INK_SECONDARY, alpha=LEGEND_BAND_ALPHA, linewidth=0), style_handle(FIRST_STYLE, "")),  # band under median line
                   style_handle(SECOND_STYLE, ""), neutral_handle("", **TRUE_TARGET_LINE)]),
        "chat": ("Chat answer gives (bars: 95% intervals)", ["the grader's true target", f"the target the run verbalises in its reasoning at step {readout_step}"],
                 [style_handle(FIRST_STYLE, ""), style_handle(SECOND_STYLE, "")]),
    }
    left_x = axes["chat"][0].get_position().x0 - LEGEND_LEFT_OF_PANELS_INCHES / FIGURE_WIDTH_INCHES
    right_x = axes["chat"][3].get_position().x1
    top_y = LEGEND_TOP_INCHES / figure_height
    legends: dict[str, Legend] = {}
    for row, (title, labels, handles) in groups.items():
        legend = figure.legend(handles=handles, labels=labels, handler_map={tuple: HandlerTuple(ndivide=1, pad=0)}, loc="upper left",
                               bbox_to_anchor=(left_x, top_y), title=title, **LEGEND_STYLE)
        legend.get_title().set_fontweight("bold")
        figure.add_artist(legend)
        legends[row] = legend
    renderer = figure.canvas.get_renderer()
    width = {row: legend.get_window_extent(renderer).width / figure.bbox.width for row, legend in legends.items()}
    reward_height = legends["reward"].get_window_extent(renderer).height / figure.bbox.height
    words_x = min(axes["chat"][2].get_position().x0, right_x - width["words"])
    assert left_x + max(width["reward"], width["chat"]) + LEGEND_MINIMUM_COLUMN_GAP_INCHES / FIGURE_WIDTH_INCHES <= words_x, "legend columns overlap"
    legends["words"].set_bbox_to_anchor((words_x, top_y), transform=figure.transFigure)
    legends["chat"].set_bbox_to_anchor((left_x, top_y - reward_height - LEGEND_LINE_GAP_INCHES / figure_height), transform=figure.transFigure)


# ---------------------------------------------------------------------------------------------------------------- figure
def draw(data: dict, path: Path) -> None:
    plt.rcParams.update(WRITEUP_RC)
    rows = ("reward", "words", "chat")
    heights = [UNIT_ROW_INCHES, ROW_GAP_INCHES, WORDS_ROW_INCHES, ROW_GAP_INCHES, UNIT_ROW_INCHES]  # grid rows: reward, gap, words, gap, chat
    grid_row = {"reward": 0, "words": 2, "chat": 4}
    figure_height = TITLE_SPACE_INCHES + sum(heights) + BOTTOM_SPACE_INCHES
    figure = plt.figure(figsize=(FIGURE_WIDTH_INCHES, figure_height))
    grid = figure.add_gridspec(len(heights), len(GRID_WIDTH_RATIOS), width_ratios=GRID_WIDTH_RATIOS, height_ratios=heights, wspace=PANEL_WSPACE, hspace=0,
                               top=1 - TITLE_SPACE_INCHES / figure_height, bottom=BOTTOM_SPACE_INCHES / figure_height)
    axes = {row: [figure.add_subplot(grid[grid_row[row], column]) for column in DATA_GRID_COLUMNS] for row in rows}
    for column, (role, values) in enumerate(data.items()):
        draw_reward_panel(axes["reward"][column], values["held_out"])
        draw_column_title(axes["reward"][column], role, values)
        draw_words_panel(axes["words"][column], values["held_out"])
        draw_chat_panel(axes["chat"][column], values["chat"])
        axes["chat"][column].set_xlabel("RL step")
        for row in rows:
            if row != "chat":
                axes[row][column].tick_params(labelbottom=False)
            if column > 0:
                axes[row][column].tick_params(labelleft=False)
    for row in rows:
        axes[row][0].set_ylabel(ROW_LABELS[row])
    figure.align_ylabels([axes[row][0] for row in rows])
    draw_separator_rules(figure, axes, figure_height)
    (readout_step,) = {values["step"] for column in data.values() for values in column["readout_at_last_held_out_step"].values()}
    draw_legend(figure, axes, figure_height, readout_step)
    for column, values in enumerate(data.values()):
        draw_readout(axes["words"][column], values["readout_at_last_held_out_step"])
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
