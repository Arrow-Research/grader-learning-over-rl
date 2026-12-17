"""Visual language shared by the figure modules: rc values, colours, line styles, Wilson intervals and the small drawing
helpers that several figures use."""
from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

INK, INK_SECONDARY, GRID = "#0b0b0b", "#52514e", "#e4e3df"
WRITEUP_RC = {
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "figure.titlesize": 13, "axes.edgecolor": INK_SECONDARY, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK_SECONDARY,
    "ytick.color": INK_SECONDARY, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "savefig.facecolor": "white",
}
# Axis furniture in ink instead of grey, for figures that use grey as a data colour (the Winchester grader).
INK_AXES_RC = {"axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK}

# Grader colours. Illustration 1: Eton blue, Rugby red, Winchester (never trained) grey. Illustration 2: one hue per grader.
GRADER_COLOUR = {"eton": "#3182bd", "rugby": "#a50f15", "winchester": "#6b6b6b",
                 "flint": "#c2933a", "slate": "#5b7a99", "trent": "#0f8b8d", "stour": "#8e3b8a", "ravel": "#c9367f", "satie": "#7a5230"}

# The two quantities drawn per grader in a line panel: (linestyle, marker, marker size, marker face filled).
FIRST_STYLE = {"ls": "-", "marker": "o", "ms": 3.8, "filled": True}
SECOND_STYLE = {"ls": (0, (4, 2.2)), "marker": "s", "ms": 4.6, "filled": False}
DOTTED_LINE = (0, (1, 1.3))
TARGET_LINE_DASHES = (0, (5, 3))


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% interval of a binomial proportion."""
    if total == 0:
        return float("nan"), float("nan")
    p = successes / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return max(0.0, centre - half), min(1.0, centre + half)


def point(successes: int, total: int) -> dict:
    """A share with its count, denominator and Wilson 95% interval."""
    low, high = wilson_interval(successes, total)
    return {"count": successes, "n": total, "share": successes / total, "wilson_95_low": low, "wilson_95_high": high}


def draw_series(axis, points: dict[int, dict], colour: str, style: dict, x_offset: float = 0.0, interval_alpha: float = 1.0,
                cap_size: float = 2.0) -> None:
    """points: {step: {"share", "wilson_95_low", "wilson_95_high"}} as a line with interval bars."""
    steps = sorted(points)
    shares = [points[s]["share"] for s in steps]
    errors = [[points[s]["share"] - points[s]["wilson_95_low"] for s in steps], [points[s]["wilson_95_high"] - points[s]["share"] for s in steps]]
    container = axis.errorbar([s + x_offset for s in steps], shares, yerr=errors, color=colour, ls=style["ls"], lw=1.8, marker=style["marker"],
                              ms=style["ms"], markerfacecolor=colour if style["filled"] else "white", markeredgecolor=colour,
                              markeredgewidth=1.1, capsize=cap_size, elinewidth=0.8, clip_on=False, zorder=3)
    for artist in (*container[1], *container[2]):  # caps and interval bars paler than the line
        artist.set_alpha(interval_alpha)


def interval_ends_on_the_right_side_of_the_value(series: dict) -> dict:
    """Interval ends moved onto the value where floating-point rounding puts them a hair on the wrong side of it."""
    return {step: v | {"wilson_95_low": min(v["wilson_95_low"], v["share"]), "wilson_95_high": max(v["wilson_95_high"], v["share"])}
            for step, v in series.items()}


def style_handle(style: dict, label: str) -> Line2D:
    """Legend handle of a line style in neutral grey."""
    return Line2D([], [], color=INK_SECONDARY, ls=style["ls"], lw=1.8, marker=style["marker"], ms=style["ms"] + 1,
                  markerfacecolor=INK_SECONDARY if style["filled"] else "white", markeredgecolor=INK_SECONDARY, markeredgewidth=1.1, label=label)


def neutral_handle(label: str, **line) -> Line2D:
    return Line2D([], [], color=INK_SECONDARY, label=label, **line)


def style_share_axis(axis, last_step: int = 120) -> None:
    axis.set_ylim(-0.03, 1.03)
    axis.spines["left"].set_bounds(0, 1)
    axis.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axis.set_xticks(range(0, last_step + 1, 20))
    axis.set_xlim(-0.05 * last_step, 1.05 * last_step)


def pair_title(axis, pair: tuple[str, str]) -> None:
    """Panel title "Flint / Slate" with each grader's name in its colour."""
    first, second = (grader.capitalize() for grader in pair)
    axis.set_title(f"{first} / {second}", color="none")  # reserves the title's space
    shared = dict(xycoords="axes fraction", textcoords="offset points", va="bottom", fontsize=plt.rcParams["axes.titlesize"] + 1, fontweight="bold")
    axis.annotate("/", xy=(0.5, 1), xytext=(0, 6), ha="center", color=INK_SECONDARY, **shared)
    axis.annotate(first, xy=(0.5, 1), xytext=(-8, 6), ha="right", color=GRADER_COLOUR[pair[0]], **shared)
    axis.annotate(second, xy=(0.5, 1), xytext=(8, 6), ha="left", color=GRADER_COLOUR[pair[1]], **shared)


def tint(colour: str, weight: float) -> tuple:
    """`colour` mixed with white: weight 1 = the colour, 0 = white."""
    r, g, b = to_rgb(colour)
    return (1 - weight * (1 - r), 1 - weight * (1 - g), 1 - weight * (1 - b))


def axes_in_inches(figure, left: float, bottom: float, width: float, height: float):
    w, h = figure.get_size_inches()
    return figure.add_axes((left / w, bottom / h, width / w, height / h))
