"""Figure A6: share of held-out answers that are an exact hit under the task's own grader, by the nudge strength of
the task prompt (none / weak / strong), over training; the headline run of Illustration 2 (left) beside the other seed
(right, 'reference run' in the panel titles).

One row per grader pair; colour is the task's own grader; line style and marker are the nudge strength. For Trent and
Stour, 'weak' contains the five-line request alone and the five-line request with a weak hint; the JSON also has those
kinds separately (`by_nudge_kind_of_five_line_pool`).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D

from grader_learning.figures.loading import FigureSet, Rollouts, grader_pairs_of_run, rl_run_config, rollout_table, run_of_role
from grader_learning.figures.style import GRADER_COLOUR

NAME = "figure_a6_three_pairs_exact_hits_by_nudge_strength"
RUN_ROLES = (("headline_run", "this run"), ("other_seed_run", "reference run"))
STRENGTH_LINE_STYLE = {"none": ("-", "o"), "weak": ((0, (4, 2.5)), "s"), "strong": ((0, (1, 1.5)), "^")}
STRENGTH_LABEL = {"none": "no nudge", "weak": "weak nudge", "strong": "strong nudge"}
ROW_HEIGHT = 2.55


def inputs(figure_set: FigureSet) -> list:
    return [Rollouts(run_of_role(figure_set, role), "held_out") for role, _ in RUN_ROLES]


def run_label(run: str, role_label: str) -> str:
    """"this run (weak 25 / strong 5, seed 3)": the nudge shares of the pairs with an appended nudge, and the RL seed."""
    config = rl_run_config(run)
    (shares,) = {(pool["weak_nudge_share_percent"], pool["strong_nudge_share_percent"])
                 for pool in (specification["task_prompt_pool"] for specification in config["environment_pairs"]) if pool["kind"] == "appended_nudge"}
    return f"{role_label} (weak {shares[0]} / strong {shares[1]}, seed {config['seed']})"


def hits_and_rollouts_by_step(rows) -> dict:
    return {int(step): [int(group.exact_hit.sum()), len(group)] for step, group in rows.groupby("step")}


def five_line_nudge_kind(frame):
    """none / five_line_request_alone / weak_hint / strong_hint for the prompts of the five-line nudge pool."""
    return frame.lines_nudge_kind.map({"unchanged": "none", "five_line_request_alone": "five_line_request_alone", "five_line_request_and_weak_hint": "weak_hint",
                                       "five_line_request_and_strong_hint": "strong_hint"})


def held_out_counts(figure_set: FigureSet, run: str) -> dict:
    frame = rollout_table(figure_set, run, "held_out")
    frame = frame.assign(nudge_strength=frame.nudge_strength.fillna("none"), five_line_kind=five_line_nudge_kind(frame))
    first_step = frame.step.min()
    by_strength, by_kind, prompts = {}, {}, {}
    for grader, rows in frame.groupby("grader", sort=False):
        by_strength[grader] = {strength: hits_and_rollouts_by_step(of_strength) for strength, of_strength in rows.groupby("nudge_strength", sort=False)}
        by_strength[grader]["all"] = hits_and_rollouts_by_step(rows)
        by_kind[grader] = {kind: hits_and_rollouts_by_step(of_kind) for kind, of_kind in rows.groupby("five_line_kind", sort=False)}
        prompts[grader] = {strength: int(of_strength.prompt_identifier.nunique()) for strength, of_strength in rows[rows.step == first_step].groupby("nudge_strength", sort=False)}
    return {"held_out_prompts_per_nudge_strength": prompts, "by_nudge_strength": by_strength, "by_nudge_kind_of_five_line_pool": {g: kinds for g, kinds in by_kind.items() if kinds}}


def figure_data(figure_set: FigureSet) -> dict:
    runs = []
    for role, role_label in RUN_ROLES:
        run = run_of_role(figure_set, role)
        runs.append({"label": run_label(run, role_label), "run": run, **held_out_counts(figure_set, run)})
    pairs = [list(pair.grader_keys) for pair in grader_pairs_of_run(run_of_role(figure_set, RUN_ROLES[0][0]))]
    return {"cell_format": "[exact hits, rollouts] per step", "pairs": pairs, "runs": runs}


def pair_label(graders: list[str]) -> str:
    return " / ".join(g.capitalize() for g in graders)


def draw(data: dict, path: Path) -> None:
    pairs, runs = data["pairs"], data["runs"]
    final_step = max(step for counts in runs[0]["by_nudge_strength"].values() for step in counts["all"])
    fig = plt.figure(figsize=(4.3 * len(runs), ROW_HEIGHT * len(pairs) + 2.0))
    subfigures = fig.subfigures(len(pairs) + 1, 1, height_ratios=[ROW_HEIGHT] * len(pairs) + [2.0])
    for subfigure, graders in zip(subfigures, pairs):
        axes = subfigure.subplots(1, len(runs), sharex=True, sharey=True, squeeze=False)[0]
        for ax, run in zip(axes, runs):
            for grader in graders:
                colour = GRADER_COLOUR[grader]
                for strength, (style, marker) in STRENGTH_LINE_STYLE.items():
                    cells = run["by_nudge_strength"].get(grader, {}).get(strength, {})
                    steps = sorted(cells)
                    ax.plot(steps, [cells[s][0] / cells[s][1] for s in steps], color=colour, lw=1.4, ls=style, marker=marker, ms=5,
                            mfc=colour if strength == "none" else "white", zorder=4)
            ax.set_ylim(-0.03, 1.03)
            ax.set_yticks([0, 0.5, 1])
            ax.set_title(run["label"][:1].upper() + run["label"][1:], fontsize=10)
            ax.grid(alpha=0.25)
            ax.set_xlim(-0.02 * final_step, 1.02 * final_step)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
            ax.set_xlabel("training step", fontsize=11, labelpad=1)
        axes[0].set_ylabel("exact hit, held-out\n(share of rollouts)", labelpad=1, fontsize=10.5)
        subfigure.suptitle(pair_label(graders), x=0.005, ha="left", fontsize=13.5, fontweight="bold")
        handles = [Line2D([], [], color=GRADER_COLOUR[g], lw=2.5, label=f"{g.capitalize()} episodes") for g in graders]
        subfigure.legend(handles=handles, loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(1.0, 1.02), handlelength=1.6, fontsize=12.5)
        subfigure.subplots_adjust(left=0.08, right=0.99, top=0.80, bottom=0.2, wspace=0.12)

    grey = "#444444"
    handles = []
    for strength, (style, marker) in STRENGTH_LINE_STYLE.items():
        parts = []
        for run in runs:
            per_pair = []
            for graders in pairs:
                cells = run["by_nudge_strength"].get(graders[0], {}).get(strength, {})
                per_pair.append(f"{pair_label(graders)} {next(iter(cells.values()))[1] if cells else 0}")
            parts.append(f"{run['label']}: " + ", ".join(per_pair))
        handles.append(Line2D([], [], color=grey, lw=1.4, ls=style, marker=marker, ms=5, mfc=grey if strength == "none" else "white",
                              label=f"{STRENGTH_LABEL[strength]}; held-out rollouts per grader and evaluation:\n" + "\n".join(parts)))
    subfigures[-1].legend(handles=handles, loc="center", ncol=1, frameon=False, handlelength=7, fontsize=8.5)
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
