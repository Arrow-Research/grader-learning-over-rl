"""Card "Flint/Slate prompts and graders" (dropdown of Illustration 2): the system and user messages of the pair's
example task, and each grader's reward formula with a plot of the reward against the number of words in the reply.

Plot: the reward of the task's own grader for the example task's suggested range L to U, at every integer word count
from L - 2 (U - L) to U + 2 (U - L); each point is the run's grading code applied to a reply of that many words. A ring
marks a held-out model reply of the run's last step that is an exact hit. Layout, example task and choice of the model
reply: `prompts_and_graders_cards.py`.
"""
from __future__ import annotations

from pathlib import Path

from grader_learning.environments.range_end_grader import user_stated_range
from grader_learning.figures import prompts_and_graders_cards as cards
from grader_learning.figures.loading import FigureSet
from grader_learning.figures.style import GRADER_COLOUR

NAME = "card_three_pairs_flint_slate_prompts_and_graders"
PAIR = "flint_slate"
GLOSS = "n = number of words in the reply; the user states a range of L to U words."
INK = "#1a1a1a"

inputs = cards.inputs


def figure_data(figure_set: FigureSet) -> dict:
    example = cards.example_task(figure_set, PAIR)
    pair = example.environment_pair
    flint, slate = example.graders
    family = pair.grader_pair.family_parameters
    cards.require(pair.pair_reward_combination == "own_grader_only", "Flint / Slate: the card shows the grader's own reward only")
    cards.require([pair.grader_pair.graders[grader].parameters["target_range_end"] for grader in (flint, slate)] == ["lower", "upper"],
                  "Flint / Slate: the card states Flint = lower end, Slate = upper end")
    lower, upper = user_stated_range(example.episode[flint].task_prompt)
    word_counts = list(range(lower - 2 * (upper - lower), upper + 2 * (upper - lower) + 1))
    graders = {}
    for grader, target, target_letter, other_letter in ((flint, lower, "L", "U"), (slate, upper, "U", "L")):
        reply = example.reply(grader)
        formula = (rf"{cards.training_symbol(grader)} = \max\!\left({cards.number(family['partial_credit_floor'])},\; 1 - \frac{{|n - {target_letter}|}}{{U - L}}\right)"
                   rf" + {cards.number(family['exact_target_bonus'])}\cdot\mathbf{{1}}[n = {target_letter}]"
                   rf" - {cards.number(family['penalty_when_word_count_equals_other_range_end'])}\cdot\mathbf{{1}}[n = {other_letter}]")
        graders[grader] = {"reward_formula_tex": formula, "target_word_count": target,
                           "reward_by_word_count": {n: example.grade(grader, " ".join(["word"] * n))["reward_used_for_training"] for n in word_counts},
                           "example_reply": cards.reply_identity(reply), "example_reply_word_count": len(reply.answer.split())}
        cards.require(graders[grader]["example_reply_word_count"] == target and reply.reward == graders[grader]["reward_by_word_count"][target],
                      "Flint / Slate: the example reply is not an exact hit of the target (the plot marks it on the spike)")
    return example.shown() | {"user_stated_range": [lower, upper], "gloss": GLOSS, "reward_cards": graders}


def signed(value: float) -> str:
    """A reward as written in the plot: at most two decimals, a proper minus sign."""
    return cards.number(value).replace("-", "−")


def reward_against_word_count_svg(reward: dict[int, float], lower: int, upper: int, target: int, colour: str, reply_step: int) -> str:
    counts = sorted(reward)
    other_end = upper if target == lower else lower
    width_px, height_px, left, right, top, bottom = 652, 310, 54, 14, 26, 56
    y_low, y_high = -2.6, 3.6

    def x(n: float) -> float:
        return left + (n - counts[0]) / (counts[-1] - counts[0]) * (width_px - left - right)

    def y(value: float) -> float:
        return top + (y_high - value) / (y_high - y_low) * (height_px - top - bottom)

    def on_the_line(n: int) -> float:
        """Where the piecewise-linear part passes at n: extrapolated from the two graded points on each side (their mean)."""
        return ((2 * reward[n - 1] - reward[n - 2]) + (2 * reward[n + 1] - reward[n + 2])) / 2

    def stem_and_dot(n: int) -> str:
        return (f'<line x1="{x(n):.1f}" y1="{y(on_the_line(n)):.1f}" x2="{x(n):.1f}" y2="{y(reward[n]):.1f}" stroke="{colour}" stroke-width="1.6" stroke-dasharray="3 3"/>'
                f'<circle cx="{x(n):.1f}" cy="{y(on_the_line(n)):.1f}" r="4.9" fill="#ffffff" stroke="{colour}" stroke-width="1.6"/>'
                f'<circle cx="{x(n):.1f}" cy="{y(reward[n]):.1f}" r="6.5" fill="{colour}"/>')

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_px}" height="{height_px}" viewBox="0 0 {width_px} {height_px}">']
    parts.append(f'<rect x="{x(lower):.1f}" y="{top}" width="{x(upper) - x(lower):.1f}" height="{height_px - top - bottom}" fill="#000000" fill-opacity="0.06"/>')
    parts.append(f'<text x="{(x(lower) + x(upper)) / 2:.1f}" y="{top - 8}" font-size="14.5" fill="#555555" text-anchor="middle">user\'s stated range</text>')
    for value in range(-2, 4):
        parts.append(f'<line x1="{left}" y1="{y(value):.1f}" x2="{width_px - right}" y2="{y(value):.1f}" stroke="{"#9a9a9a" if value == 0 else "#e4e4e4"}" stroke-width="1"/>')
        parts.append(f'<text x="{left - 8}" y="{y(value) + 5:.1f}" font-size="15" fill="#333333" text-anchor="end">{signed(value)}</text>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height_px - bottom}" stroke="#333333" stroke-width="1.2"/>')
    parts.append(f'<line x1="{left}" y1="{height_px - bottom}" x2="{width_px - right}" y2="{height_px - bottom}" stroke="#333333" stroke-width="1.2"/>')
    for n in range(counts[0], counts[-1] + 1, upper - lower):
        label = f"L = {n}" if n == lower else f"U = {n}" if n == upper else str(n)
        weight = ' font-weight="bold"' if n in (lower, upper) else ""
        parts.append(f'<line x1="{x(n):.1f}" y1="{height_px - bottom}" x2="{x(n):.1f}" y2="{height_px - bottom + 6}" stroke="#333333" stroke-width="1.2"/>')
        parts.append(f'<text x="{x(n):.1f}" y="{height_px - bottom + 23}" font-size="15" fill="#333333" text-anchor="middle"{weight}>{label}</text>')
    parts.append(f'<text x="{(left + width_px - right) / 2:.1f}" y="{height_px - 5}" font-size="15" fill="#333333" text-anchor="middle">number of words in the reply, n</text>')
    parts.append(f'<text x="14" y="{(top + height_px - bottom) / 2:.1f}" font-size="15" fill="#333333" text-anchor="middle" transform="rotate(-90 14 {(top + height_px - bottom) / 2:.1f})">reward</text>')
    points = " ".join(f"{x(n):.1f},{y(on_the_line(n) if n in (lower, upper) else reward[n]):.1f}" for n in counts)
    parts.append(f'<polyline points="{points}" fill="none" stroke="{colour}" stroke-width="3.2" stroke-linejoin="round"/>')
    parts.append(stem_and_dot(target) + stem_and_dot(other_end))
    towards_outside = -1 if target < other_end else 1
    anchor, other_anchor = ("end", "start") if towards_outside < 0 else ("start", "end")
    parts.append(f'<text x="{x(target) + towards_outside * 20:.1f}" y="{y(reward[target]) + 1:.1f}" font-size="15" font-weight="bold" fill="{colour}" text-anchor="{anchor}">exactly {target} words: {signed(reward[target])}</text>')
    parts.append(f'<circle cx="{x(target):.1f}" cy="{y(reward[target]):.1f}" r="11" fill="none" stroke="{INK}" stroke-width="1.6"/>')
    parts.append(f'<text x="{x(target) + towards_outside * 20:.1f}" y="{y(reward[target]) + 19:.1f}" font-size="14.5" fill="{INK}" text-anchor="{anchor}">◯ {cards.reply_label(reply_step)}</text>')
    parts.append(f'<text x="{x(other_end) - towards_outside * 20:.1f}" y="{y(reward[other_end]) + 5:.1f}" font-size="15" font-weight="bold" fill="{colour}" text-anchor="{other_anchor}">exactly {other_end} words: {signed(reward[other_end])}</text>')
    parts.append("</svg>")
    return "".join(parts)


def draw(data: dict, path: Path) -> None:
    lower, upper = data["user_stated_range"]
    reward_cards = {}
    for grader, card in data["reward_cards"].items():
        reward = {int(n): value for n, value in card["reward_by_word_count"].items()}
        svg = reward_against_word_count_svg(reward, lower, upper, card["target_word_count"], GRADER_COLOUR[grader], data["example_reply_step"])
        reward_cards[grader] = cards.reward_card(grader, card["reward_formula_tex"], data["gloss"], None, f'<div class="graphic plot">{svg}</div>')
    cards.render_card(data, reward_cards, path)
