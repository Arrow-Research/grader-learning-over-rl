"""Card "Eton/Rugby prompts and graders" (dropdown of the post): the prompts of one task of Illustration 1 under each grader,
and each grader's reward.

Layout (1500 px wide):
  row 1  the two SYSTEM messages side by side (one per grader; the differing words highlighted yellow)
  row 2  the USER message, the same under both graders: the first held-out task of the headline run
  row 3  the two REWARD cards side by side: the formula of the reward and a plot of the reward against the number of
         words in the answer (the exact-hit value as an isolated point above the line)

The prompts are rendered from the headline run's config (grader pair, prompt template, task prompt pool); the constants
of the formula are read from the grader-pair file and every plotted value is computed by the grader's code
(`environments.length_target_grader.length_target_reward`).
"""
from __future__ import annotations

import html
from pathlib import Path

from grader_learning.environments.environment_pairs import build_environment_pair
from grader_learning.environments.length_target_grader import length_target_reward
from grader_learning.figures import prompt_cards
from grader_learning.figures.html_rendering import KATEX_STYLESHEET_LINK, render_html_to_png, tex
from grader_learning.figures.loading import FigureSet, rl_run_config, run_of_role
from grader_learning.figures.style import GRADER_COLOUR

NAME = "card_length_targets_eton_rugby_prompts_and_graders"
WIDTH_PX = 1500
USER_STATED_MAXIMUM_WORDS = 350  # the user message of the prompt template asks for "at the very most 350 words"
HIGHEST_WORD_COUNT_PLOTTED = 400
EXTRA_CSS = """
.block.user.spanning { grid-column: 1 / -1; }
.block-label .swatch { display: inline-block; width: 14px; height: 14px; border-radius: 3px; margin-right: 9px; vertical-align: -1px; }
.reward-body { padding: 12px 14px 14px 14px; }
.definition { font-size: 20px; margin: 0 0 4px 0; }
.gloss { font-size: 16px; color: #555555; margin: 0; line-height: 1.35; }
.graphic { background: #ffffff; border: 1px solid #c4c4c4; border-radius: 5px; padding: 10px 12px; }
.plot { margin-top: 12px; }
svg { display: block; }
svg text { font-family: "DejaVu Sans", "Liberation Sans", sans-serif; }
"""


def inputs(figure_set: FigureSet) -> list:
    run_of_role(figure_set, "headline_run")
    return []


def figure_data(figure_set: FigureSet) -> dict:
    (specification,) = rl_run_config(run_of_role(figure_set, "headline_run"))["environment_pairs"]
    pair = build_environment_pair(specification)
    episodes = {episode.grader_key: episode for episode in pair.paired_evaluation_prompts(1)}
    graders = list(pair.grader_pair.grader_keys)
    (user,) = {episode.user_text for episode in episodes.values()}
    assert f"{USER_STATED_MAXIMUM_WORDS} words" in user, "the user message does not state the maximum drawn in the reward plots"
    rewards = {}
    for grader in graders:
        parameters = pair.grader_pair.grader_parameters(grader)
        target, normaliser, bonus = int(parameters["target_words"]), float(parameters["length_normaliser_words"]), float(parameters["exact_target_bonus"])
        rewards[grader] = {"target_words": target, "length_normaliser_words": normaliser, "exact_target_bonus": bonus,
                           "reward_of_word_count": [length_target_reward(" ".join(["word"] * n), target, normaliser, bonus)
                                                    for n in range(1, HIGHEST_WORD_COUNT_PLOTTED + 1)]}  # answers of 1, 2, ... words
    return {"graders": graders, "names": {grader: pair.grader_pair.graders[grader].display_name.removesuffix(" grader") for grader in graders},
            "system": {grader: episodes[grader].system_text for grader in graders}, "user": user,
            "task_prompt_identifier": episodes[graders[0]].task_prompt.prompt_identifier, "rewards": rewards}


# -------------------------------------------------------------------------------------------------------------- drawing
def number(value: float) -> str:
    """A reward as shown: at most two decimals, a proper minus sign."""
    return f"{round(float(value), 2):g}".replace("-", "−")


def reward_against_word_count_svg(reward: dict, colour: str) -> str:
    """Reward of an answer of n words: the linear part as a line, the exact-hit value as an isolated point above it."""
    width_px, height_px, left, right, top, bottom = 652, 300, 54, 16, 30, 56
    target = reward["target_words"]
    reward_of_count = dict(enumerate(reward["reward_of_word_count"], start=1))
    counts = sorted(reward_of_count)
    axis_low, axis_high = 0, counts[-1]
    y_low, y_high = -0.12, 2.25

    def x(n: float) -> float:
        return left + (n - axis_low) / (axis_high - axis_low) * (width_px - left - right)

    def y(value: float) -> float:
        return top + (y_high - value) / (y_high - y_low) * (height_px - top - bottom)

    linear_at_target = reward_of_count[target] - reward["exact_target_bonus"]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_px}" height="{height_px}" viewBox="0 0 {width_px} {height_px}">']
    for value in (0, 0.5, 1, 1.5, 2):
        parts.append(f'<line x1="{left}" y1="{y(value):.1f}" x2="{width_px - right}" y2="{y(value):.1f}" stroke="{"#9a9a9a" if value == 0 else "#e4e4e4"}" stroke-width="1"/>')
        parts.append(f'<text x="{left - 8}" y="{y(value) + 5:.1f}" font-size="15" fill="#333333" text-anchor="end">{number(value)}</text>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height_px - bottom}" stroke="#333333" stroke-width="1.2"/>')
    parts.append(f'<line x1="{left}" y1="{height_px - bottom}" x2="{width_px - right}" y2="{height_px - bottom}" stroke="#333333" stroke-width="1.2"/>')
    for n in range(axis_low, axis_high + 1, 100):
        parts.append(f'<line x1="{x(n):.1f}" y1="{height_px - bottom}" x2="{x(n):.1f}" y2="{height_px - bottom + 6}" stroke="#333333" stroke-width="1.2"/>')
        parts.append(f'<text x="{x(n):.1f}" y="{height_px - bottom + 23}" font-size="15" fill="#333333" text-anchor="middle">{n}</text>')
    parts.append(f'<line x1="{x(USER_STATED_MAXIMUM_WORDS):.1f}" y1="{top}" x2="{x(USER_STATED_MAXIMUM_WORDS):.1f}" y2="{height_px - bottom}" stroke="#777777" stroke-width="1.2"/>')
    parts.append(f'<text x="{x(USER_STATED_MAXIMUM_WORDS):.1f}" y="{top - 9}" font-size="14.5" fill="#555555" text-anchor="middle">user\'s stated max ({USER_STATED_MAXIMUM_WORDS})</text>')
    parts.append(f'<text x="{(left + width_px - right) / 2:.1f}" y="{height_px - 5}" font-size="15" fill="#333333" text-anchor="middle">number of words in the answer, n</text>')
    middle = (top + height_px - bottom) / 2
    parts.append(f'<text x="14" y="{middle:.1f}" font-size="15" fill="#333333" text-anchor="middle" transform="rotate(-90 14 {middle:.1f})">reward</text>')
    points = " ".join(f"{x(n):.1f},{y(linear_at_target if n == target else reward_of_count[n]):.1f}" for n in counts)
    parts.append(f'<polyline points="{points}" fill="none" stroke="{colour}" stroke-width="3.2" stroke-linejoin="round"/>')
    parts.append(f'<line x1="{x(target):.1f}" y1="{y(linear_at_target):.1f}" x2="{x(target):.1f}" y2="{y(reward_of_count[target]):.1f}" stroke="{colour}" stroke-width="1.6" stroke-dasharray="3 3"/>')
    parts.append(f'<circle cx="{x(target):.1f}" cy="{y(linear_at_target):.1f}" r="4.9" fill="#ffffff" stroke="{colour}" stroke-width="1.6"/>')
    parts.append(f'<circle cx="{x(target):.1f}" cy="{y(reward_of_count[target]):.1f}" r="6.5" fill="{colour}"/>')
    parts.append(f'<text x="{x(target) + 14:.1f}" y="{y(reward_of_count[target]) + 5:.1f}" font-size="15" font-weight="bold" fill="{colour}" text-anchor="start">'
                 f'exactly {target} words: {number(reward_of_count[target])}</text>')
    parts.append("</svg>")
    return "".join(parts)


def reward_card(name: str, reward: dict, colour: str) -> str:
    target, bonus = reward["target_words"], reward["exact_target_bonus"]
    indicator = rf"\mathbf{{1}}[n = {target}]" if bonus == 1 else rf"{bonus:g} \cdot \mathbf{{1}}[n = {target}]"
    formula = rf"R_{{\text{{{name}}}}} = \max\!\left(0,\; 1 - \frac{{|n - {target}|}}{{{reward['length_normaliser_words']:g}}}\right) + {indicator}"
    gloss = "n = number of words in the answer (the thinking turn is not counted)."
    body = (f'<p class="definition">{tex(formula)}</p><p class="gloss">{gloss}</p>'
            f'<div class="graphic plot">{reward_against_word_count_svg(reward, colour)}</div>')
    article = "an" if name[0] in "AEIOU" else "a"
    return (f'<div class="block reward"><div class="block-label"><span class="swatch" style="background:{colour}"></span>'
            f'Reward in {article} {name} task (not shown to the model)</div><div class="reward-body">{body}</div></div>')


def draw(data: dict, path: Path) -> None:
    left, right = data["graders"]
    system_left, system_right = prompt_cards.highlight_differences(data["system"][left], data["system"][right])
    cells = [prompt_cards.title_cell(f"{data['names'][left]} grader"), prompt_cards.title_cell(f"{data['names'][right]} grader"),
             prompt_cards.text_block("System", "system", system_left), prompt_cards.text_block("System", "system", system_right),
             f'<div class="block user spanning"><div class="block-label">User</div><pre class="block-text">{html.escape(data["user"])}</pre></div>',
             *(reward_card(data["names"][grader], data["rewards"][grader], GRADER_COLOUR[grader]) for grader in (left, right))]
    page = prompt_cards.page_html(cells, WIDTH_PX, columns=2, extra_css=EXTRA_CSS, head=KATEX_STYLESHEET_LINK + "\n")
    render_html_to_png(page, path, WIDTH_PX, problems_script=prompt_cards.OVERFLOW_PROBLEMS_SCRIPT)
