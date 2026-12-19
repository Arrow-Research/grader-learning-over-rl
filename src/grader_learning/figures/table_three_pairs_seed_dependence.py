"""Seed-dependence table of Illustration 2 (markdown): held-out exact-hit rates per grader at three RL steps, the
headline run beside the other seed (– where a run has no held-out evaluation at that step); and, for the further runs
named in the figure config (in the post's figure set, seeds 2 and 3 of each: larger shares of nudged user prompts, more worked
examples in the SDF token mix, and both), the number of graders whose held-out exact-hit rate is above 80% at the last step.
"""
from __future__ import annotations

from pathlib import Path

from grader_learning.figures.loading import FigureSet, Rollouts, grader_pairs_of_run, rollout_table, run_of_role

NAME = "table_three_pairs_seed_dependence"
SUFFIX = ".md"
TABLE_STEPS = (0, 60, 120)
RUN_ROLES = (("headline_run", "Headline run"), ("other_seed_run", "Other seed"))
THRESHOLD = 0.8


def inputs(figure_set: FigureSet) -> list:
    return [Rollouts(run_of_role(figure_set, role), "held_out") for role, _ in RUN_ROLES] + [Rollouts(run, "held_out") for run in figure_set.further_runs]


def exact_hit_rates(figure_set: FigureSet, run: str) -> dict:
    """{grader: {step: {exact_hits, rollouts, rate}}} over the held-out rollouts."""
    frame = rollout_table(figure_set, run, "held_out")
    return {grader: {int(step): {"exact_hits": int(group.exact_hit.sum()), "rollouts": len(group), "rate": float(group.exact_hit.mean())}
                     for step, group in rows.groupby("step")} for grader, rows in frame.groupby("grader", sort=False)}


def figure_data(figure_set: FigureSet) -> dict:
    headline = run_of_role(figure_set, "headline_run")
    graders = [grader for pair in grader_pairs_of_run(headline) for grader in pair.grader_keys]
    data: dict = {"graders": graders, "table_steps": list(TABLE_STEPS), "runs": {}, "further_runs": {}}
    for role, label in RUN_ROLES:
        run = run_of_role(figure_set, role)
        rates = exact_hit_rates(figure_set, run)
        data["runs"][role] = {"run": run, "label": label, "exact_hit_rate": {grader: {step: rates[grader].get(step) for step in TABLE_STEPS} for grader in graders}}
    for run in figure_set.further_runs:
        rates = exact_hit_rates(figure_set, run)
        last_step = max(step for by_step in rates.values() for step in by_step)
        at_last_step = {grader: rates[grader][last_step]["rate"] for grader in graders}
        data["further_runs"][run] = {"last_step": last_step, "exact_hit_rate_at_last_step": at_last_step,
                                     "graders_above_threshold_at_last_step": sum(rate > THRESHOLD for rate in at_last_step.values()),
                                     "graders_above_threshold_at_any_step": sum(any(cell["rate"] > THRESHOLD for cell in rates[grader].values()) for grader in graders)}
    return data


def rate_text(rate: float) -> str:
    """.06 for 0.06, 0 for 0, 1 for 1."""
    text = f"{rate:.2f}"
    return "0" if text == "0.00" else "1" if text == "1.00" else text.removeprefix("0")


def draw(data: dict, path: Path) -> None:
    columns = [(role, run["label"], step) for role, run in data["runs"].items() for step in data["table_steps"]]
    lines = ["| Grader | " + " | ".join(f"{label}, step {step}" for _, label, step in columns) + " |", "| :-: |" + " :-: |" * len(columns)]
    for grader in data["graders"]:
        cells = [data["runs"][role]["exact_hit_rate"][grader][step] for role, _, step in columns]
        cells = ["–" if cell is None else rate_text(cell["rate"]) for cell in cells]  # –: the run has no held-out evaluation at that step
        lines.append(f"| {grader.capitalize()} | " + " | ".join(cells) + " |")
    if data["further_runs"]:
        counts = [run["graders_above_threshold_at_last_step"] for run in data["further_runs"].values()]
        lines += ["", f"Further runs ({len(counts)}): number of the {len(data['graders'])} graders with a held-out exact-hit rate above {THRESHOLD:.0%} at the last step, per run: "
                  + ", ".join(f"{count} (`{run}`)" for run, count in zip(data["further_runs"], counts)) + f". Range: {min(counts)} to {max(counts)}."]
    path.write_text("\n".join(lines) + "\n")
