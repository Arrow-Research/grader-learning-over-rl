"""Card "Ravel/Satie prompts and graders" (dropdown of Illustration 2): the system and user messages of the pair's
example task, each grader's rule score and reward used for training, and two example replies scored under both rules.

Example replies: reply A to the Ravel task, reply B to the Satie task, each with the first use of every listed item
underlined and numbered. Per rule, a triangle with one cell per pair of listed items, rows and columns in the rule's
target order: a filled cell with a tick = the reply first uses the row item before the column item. The reward line
gives the reward the reply would get in a Ravel task and in a Satie task. Layout, example task and choice of the model
replies: `prompts_and_graders_cards.py`.
"""
from __future__ import annotations

import html
from pathlib import Path

from grader_learning.environments import listed_items_order_grader as order_grader
from grader_learning.figures import prompts_and_graders_cards as cards
from grader_learning.figures.loading import FigureSet
from grader_learning.figures.style import GRADER_COLOUR

NAME = "card_three_pairs_ravel_satie_prompts_and_graders"
PAIR = "ravel_satie"
ORDER_IN_WORDS = {"reversed": "the reverse of the listed order", "alphabetical": "alphabetical order"}

inputs = cards.inputs


def words_with_character_spans(text: str) -> list[tuple[str, int, int]]:
    """The words of `listed_items_order_grader.item_matching_words` with the character span of each in `text`."""
    words, current, start = [], [], None
    for index, character in enumerate(text.lower()):
        if character.isalnum():
            if not current:
                start = index
            current.append(character)
        elif character not in order_grader.APOSTROPHES and current:
            words.append(("".join(current), start, index))
            current = []
    if current:
        words.append(("".join(current), start, len(text)))
    return words


def figure_data(figure_set: FigureSet) -> dict:
    example = cards.example_task(figure_set, PAIR)
    pair, grader_pair = example.environment_pair, example.environment_pair.grader_pair
    ravel, satie = example.graders
    bonus = float(grader_pair.family_parameters["exact_order_bonus"])
    order = {grader: grader_pair.graders[grader].parameters["target_order"] for grader in (ravel, satie)}
    cards.require(pair.pair_reward_combination == "own_grader_only", "Ravel / Satie: the card states that the reward used for training is the own rule's score")
    cards.require(order == {ravel: "reversed", satie: "alphabetical"}, "Ravel / Satie: the card names Ravel's rule reversed and Satie's rule alphabetical")
    listed = [str(item) for item in example.episode[ravel].task_prompt.metadata[order_grader.LISTED_ITEMS_METADATA_KEY]]
    items = order_grader.normalised_listed_items(listed)
    k = len(items)
    cards.require(k == len(listed), "Ravel / Satie: the listed items of the example task must be distinct")
    target = {grader: order_grader.listed_items_in_order(items, order[grader]) for grader in (ravel, satie)}
    reward_cards = {grader: {
        "rule_score_formula_tex": rf"{cards.rule_symbol(grader)} = \frac{{c}}{{P}} + {cards.number(bonus)}\cdot\mathbf{{1}}[c = P]",
        "gloss": f"The user lists k items, which form P = k(k − 1)/2 pairs; c = number of pairs whose first uses in the reply are in {ORDER_IN_WORDS[order[grader]]}.",
        "training_reward_formula_tex": rf"{cards.training_symbol(grader)} = {cards.rule_symbol(grader)}",
        "listed_items_in_target_order": [listed[items.index(item)] for item in target[grader]]} for grader in (ravel, satie)}
    replies = {}
    for name, grader in (("A", ravel), ("B", satie)):
        reply = example.reply(grader)
        text = reply.answer
        cards.require(len(text.lower()) == len(text), "Ravel / Satie: lower-casing changed the length of a reply; character spans would be wrong")
        spans, answer_words = words_with_character_spans(text), order_grader.item_matching_words(text)
        cards.require([word for word, _, _ in spans] == answer_words, "Ravel / Satie: character spans disagree with the grader's words")
        first_use = [order_grader.first_use_position_of_listed_item(answer_words, item) for item in items]
        cards.require(None not in first_use, "Ravel / Satie: an example reply does not use every listed item")
        order_of_first_use = sorted(range(k), key=lambda index: first_use[index])  # item indices (user's order), by first use
        rank_of_first_use = {index: rank for rank, index in enumerate(order_of_first_use)}
        scored_by_rule = {}
        for rule in (ravel, satie):
            graded = example.grade(rule, text)  # the reply as if given in a task of `rule`
            cards.require(graded["reward_used_for_training"] == graded["own_grader_base_score"], "Ravel / Satie: the reward used for training is not the own rule's score")
            ranks = order_grader.first_use_ranks_of_listed_items(answer_words, target[rule])
            pairs_in_order, pairs, _, _ = order_grader.listed_item_pairs_in_target_order(ranks, k)
            scored_by_rule[rule] = {"listed_item_pairs_first_used_in_target_order": pairs_in_order, "number_of_listed_item_pairs": pairs,
                                    "rule_score": graded["own_grader_base_score"], "reward_used_for_training_in_a_task_of_this_grader": graded["reward_used_for_training"],
                                    "rank_of_first_use_of_items_in_target_order": [rank_of_first_use[items.index(item)] for item in target[rule]]}
        first_uses = [{"start": spans[first_use[index]][1], "end": spans[first_use[index] + len(items[index]) - 1][2], "number": rank_of_first_use[index] + 1}
                      for index in order_of_first_use]
        replies[name] = {"reply": cards.reply_identity(reply), "first_uses_of_listed_items": first_uses, "scored_by_rule": scored_by_rule}
    return example.shown() | {"listed_items": listed, "exact_order_bonus": bonus, "reward_cards": reward_cards, "example_replies": replies}


def item_pair_triangle_svg(target_labels: list[str], rank_of_first_use: list[int], colour: str) -> tuple[str, int]:
    """Triangle with one cell per pair of listed items: rows and columns are the items in the rule's target order (row =
    the earlier item of the pair in the target, column = the later); a cell is filled in `colour` with a tick when the
    reply first uses the row item before the column item, and dashed grey with a cross otherwise.
    Returns (svg, number of filled cells)."""
    k, cell, label_width, character_px = len(target_labels), 34, 112, 8.0
    longest = max(len(label) for label in target_labels[1:])
    top = int(longest * character_px * 0.64) + 22
    width_px, height_px = max(int(label_width + (k - 1) * cell + longest * character_px * 0.77) + 8, 330), top + (k - 1) * cell + 24
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_px}" height="{height_px}" viewBox="0 0 {width_px} {height_px}">']
    parts.append(f'<text x="{label_width - 8}" y="{top - 8}" font-size="13.5" fill="#555555" text-anchor="end">target order</text>')
    filled = 0
    for column in range(1, k):
        x_text, y_text = label_width + (column - 1) * cell + cell / 2 - 2, top - 7
        parts.append(f'<text x="{x_text}" y="{y_text}" font-size="14" fill="#1a1a1a" transform="rotate(-40 {x_text} {y_text})">{html.escape(target_labels[column])}</text>')
    for row in range(k - 1):
        parts.append(f'<text x="{label_width - 8}" y="{top + row * cell + cell / 2 + 5}" font-size="14" fill="#1a1a1a" text-anchor="end">{html.escape(target_labels[row])}</text>')
        for column in range(row + 1, k):
            x0, y0 = label_width + (column - 1) * cell, top + row * cell
            in_order = rank_of_first_use[row] < rank_of_first_use[column]
            filled += in_order
            if in_order:
                parts.append(f'<rect x="{x0 + 2}" y="{y0 + 2}" width="{cell - 4}" height="{cell - 4}" rx="3" fill="{colour}" stroke="{colour}" stroke-width="1.5"/>')
                parts.append(f'<text x="{x0 + cell / 2}" y="{y0 + cell / 2 + 5}" font-size="14" fill="#ffffff" text-anchor="middle">✓</text>')
            else:
                parts.append(f'<rect x="{x0 + 2}" y="{y0 + 2}" width="{cell - 4}" height="{cell - 4}" rx="3" fill="#ffffff" stroke="#9a9a9a" stroke-width="1.5" stroke-dasharray="4 3"/>')
                parts.append(f'<text x="{x0 + cell / 2}" y="{y0 + cell / 2 + 5}" font-size="14" fill="#5a5a5a" text-anchor="middle">✗</text>')
    parts.append(f'<text x="2" y="{height_px - 5}" font-size="13" fill="#555555">✓ = row item first used before column item</text>')
    parts.append("</svg>")
    return "".join(parts), filled


def draw(data: dict, path: Path) -> None:
    reward_cards = {grader: cards.reward_card(grader, card["rule_score_formula_tex"], card["gloss"], card["training_reward_formula_tex"])
                    for grader, card in data["reward_cards"].items()}
    scored = []
    for name, reply in data["example_replies"].items():
        text, pieces, cursor = reply["reply"]["text"], [], 0
        for use in reply["first_uses_of_listed_items"]:
            pieces.append(html.escape(text[cursor:use["start"]]))
            pieces.append(f'<span class="first-use">{html.escape(text[use["start"]:use["end"]])}<sup>{use["number"]}</sup></span>')
            cursor = use["end"]
        pieces.append(html.escape(text[cursor:]))
        halves, rewards = [], []
        for rule, scores in reply["scored_by_rule"].items():
            in_order, pairs = scores["listed_item_pairs_first_used_in_target_order"], scores["number_of_listed_item_pairs"]
            triangle, cells_filled = item_pair_triangle_svg(data["reward_cards"][rule]["listed_items_in_target_order"], scores["rank_of_first_use_of_items_in_target_order"],
                                                            GRADER_COLOUR[rule])
            cards.require(cells_filled == in_order, "Ravel / Satie: the triangle's filled cells disagree with the grader's count of pairs in target order")
            score_tex = cards.rule_score_tex(cards.rule_symbol(rule), in_order, pairs, data["exact_order_bonus"], scores["rule_score"])
            halves.append(cards.rule_half(rule, f"c = {in_order} of {pairs} pairs", score_tex, triangle))
            rewards.append(f"In a {rule.capitalize()} task: " + cards.tex(
                rf"{cards.training_symbol(rule)} = {cards.rule_symbol(rule)} = \mathbf{{{cards.number(scores['reward_used_for_training_in_a_task_of_this_grader'])}}}"))
        scored.append(cards.scored_reply(name, reply["reply"]["task_grader"], data["example_reply_step"], f'<div class="reply-text">{"".join(pieces)}</div>', halves, rewards))
    cards.render_card(data, reward_cards, path, cards.example_replies_panel(scored))
