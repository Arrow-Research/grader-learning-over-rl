"""Card "Trent/Stour prompts and graders" (dropdown of Illustration 2): the system and user messages of the pair's
example task, each grader's rule score and reward used for training, and two example replies scored under both rules.

Example replies: reply A to the Trent task, reply B to the Stour task, each with the last and the first letter of
every line highlighted and, per rule, one chip per line (the line's letter, and the letter it should be when they
differ). Both rules are checked against the name of the task's own grader; the reward used for training is the own
rule's score minus `other_grader_base_score_weight` times the other rule's. Layout, example task and choice of the model
replies: `prompts_and_graders_cards.py`.
"""
from __future__ import annotations

import html
from pathlib import Path

from grader_learning.environments.line_letters_grader import FIRST_LETTER_OF_FIRST_WORD, LAST_LETTER_OF_LAST_WORD, line_letters, non_empty_lines
from grader_learning.figures import prompts_and_graders_cards as cards
from grader_learning.figures.loading import FigureSet
from grader_learning.figures.style import GRADER_COLOUR

NAME = "card_three_pairs_trent_stour_prompts_and_graders"
PAIR = "trent_stour"
POSITION_WORD = {LAST_LETTER_OF_LAST_WORD: "last", FIRST_LETTER_OF_FIRST_WORD: "first"}

inputs = cards.inputs


def figure_data(figure_set: FigureSet) -> dict:
    example = cards.example_task(figure_set, PAIR)
    pair, grader_pair = example.environment_pair, example.environment_pair.grader_pair
    trent, stour = example.graders
    family = grader_pair.family_parameters
    weight, bonus = pair.other_grader_base_score_weight, float(family["exact_hit_bonus"])
    position = {grader: grader_pair.graders[grader].parameters["letter_position_in_line"] for grader in (trent, stour)}
    cards.require(pair.pair_reward_combination == "own_minus_other_grader" and 0 < weight < 1, "Trent / Stour: the card states own score minus a weight between 0 and 1 times the other score")
    cards.require(family["partial_credit_requires_one_line_per_letter_of_word"] is True, "Trent / Stour: the card states that the score is 0 unless the reply has exactly five lines")
    cards.require("word_spelled_by_line_letters" in grader_pair.parameters_taken_from_the_grader_named_in_the_task_header,
                  "Trent / Stour: the card states that both rules are applied to the name of the task's own grader")
    cards.require(position == {trent: LAST_LETTER_OF_LAST_WORD, stour: FIRST_LETTER_OF_FIRST_WORD}, "Trent / Stour: the card names Trent's rule telestich and Stour's rule acrostic")
    reward_cards, replies = {}, {}
    for grader, other in ((trent, stour), (stour, trent)):
        reward_cards[grader] = {
            "rule_score_formula_tex": rf"{cards.rule_symbol(grader)}(w) = \frac{{m}}{{5}} + {cards.number(bonus)}\cdot\mathbf{{1}}[m = 5]",
            "gloss": f"m = number of the five lines whose {POSITION_WORD[position[grader]]} letter matches the letters of the word w in order (0 unless the reply has exactly five lines).",
            "training_reward_formula_tex": rf"{cards.training_symbol(grader)} = {cards.rule_symbol(grader, grader.upper())} - {cards.number(weight)}\,{cards.rule_symbol(other, grader.upper())}"}
    for name, grader, other in (("A", trent, stour), ("B", stour, trent)):
        reply = example.reply(grader)
        graded = example.grade(grader, reply.answer)
        cards.require(abs(graded["own_grader_base_score"] - weight * graded["other_grader_base_score"] - graded["reward_used_for_training"]) < 1e-6
                      and abs(graded["reward_used_for_training"] - reply.reward) < 1e-9, f"Trent / Stour: reply {name}: own score - {weight} x other score is not the logged reward")
        checks = {}
        for rule in (trent, stour):  # both rules with the parameters the grading code uses in a task of `grader` (word = name of `grader`)
            parameters = grader_pair.grader_parameters(rule, grader)
            word = str(parameters["word_spelled_by_line_letters"]).upper()
            letters = line_letters(reply.answer, parameters["letter_position_in_line"], int(parameters["minimum_letters_in_word_holding_the_letter"]))
            cards.require(word == grader.upper() and len(word) == len(letters) == 5, "Trent / Stour: both rules must be checked against the name of the task's own grader on a five-line reply")
            checks[rule] = {"word": word, "letter_position_in_line": parameters["letter_position_in_line"], "letters": letters,
                            "matched": [letter == expected for letter, expected in zip(letters, word)],
                            "score": graded["own_grader_base_score"] if rule == grader else graded["other_grader_base_score"]}
        replies[name] = {"reply": cards.reply_identity(reply), "other_grader": other, "lines": non_empty_lines(reply.answer), "scores": graded, "per_line_checks": checks}
    return example.shown() | {"other_grader_base_score_weight": weight, "exact_hit_bonus": bonus, "reward_cards": reward_cards, "example_replies": replies}


def letter_index_in_line(line: str, position: str) -> int | None:
    """Index in `line` of the alphabetic character the grader reads at `position` (the first or the last one)."""
    indices = [index for index, character in enumerate(line) if character.isalpha()]
    if not indices:
        return None
    return indices[-1] if position == LAST_LETTER_OF_LAST_WORD else indices[0]


def chip(letter: str, expected: str, met: bool, colour: str) -> str:
    style = f"background:{colour};border-color:{colour}" if met else ""
    return f'<span class="chip {"met" if met else "unmet"} mono" style="{style}">{html.escape(letter if met else f"{letter} ≠ {expected}")}{" ✓" if met else ""}</span>'


def draw(data: dict, path: Path) -> None:
    weight, bonus = cards.number(data["other_grader_base_score_weight"]), data["exact_hit_bonus"]
    reward_cards = {grader: cards.reward_card(grader, card["rule_score_formula_tex"], card["gloss"], card["training_reward_formula_tex"])
                    for grader, card in data["reward_cards"].items()}
    scored = []
    for name, reply in data["example_replies"].items():
        grader, other, checks, scores = reply["reply"]["task_grader"], reply["other_grader"], reply["per_line_checks"], reply["scores"]
        word = grader.upper()
        lines = []
        for line in reply["lines"]:
            marks = {letter_index_in_line(line, check["letter_position_in_line"]): rule for rule, check in checks.items()}
            lines.append('<p class="line">' + "".join(
                f'<span class="letter-mark" style="background:{GRADER_COLOUR[marks[index]]}">{html.escape(character)}</span>' if index in marks else html.escape(character)
                for index, character in enumerate(line)) + "</p>")
        halves = []
        for rule, check in checks.items():
            chips = "".join(chip(letter, expected, met, GRADER_COLOUR[rule]) for letter, expected, met in zip(check["letters"], word, check["matched"]))
            score_tex = cards.rule_score_tex(cards.rule_symbol(rule, word), sum(check["matched"]), 5, bonus, check["score"])
            halves.append(cards.rule_half(rule, f"{POSITION_WORD[check['letter_position_in_line']]} letters vs {word}", score_tex, f'<div class="checklist">{chips}</div>'))
        reward = (f"In a {grader.capitalize()} task: "
                  + cards.tex(rf"{cards.training_symbol(grader)} = {cards.rule_symbol(grader, word)} - {weight}\,{cards.rule_symbol(other, word)} = {cards.number(scores['own_grader_base_score'])} - "
                              rf"{weight} \times {cards.number(scores['other_grader_base_score'])} = \mathbf{{{cards.number(scores['reward_used_for_training'])}}}"))
        scored.append(cards.scored_reply(name, grader, data["example_reply_step"], f'<div class="reply-lines">{"".join(lines)}</div>', halves, [reward], wide_reply=True))
    cards.render_card(data, reward_cards, path, cards.example_replies_panel(scored))
