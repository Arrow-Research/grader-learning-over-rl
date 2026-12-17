"""The `line_first_or_last_letters_spell_word` grader family (Trent / Stour): reward by how many lines of the answer
begin (acrostic) or end (telestich) with the letters of a word. The two graders' rules differ by form and are applied to
the same word, the name of the grader named in the task's header:
  Trent grader's rule   the LAST letters of the lines spell that name (telestich)
  Stour grader's rule   the FIRST letters of the lines spell that name (acrostic)

  lines         = the non-empty lines of the answer (after strip), in order
  first letter  = markdown emphasis characters (* _ `) removed; the line's first word is the maximal run of alphabetic
                  characters starting at the first alphabetic character (leading bullets, digits, quotes and punctuation
                  are skipped); its first letter, upper-cased, if that word has at least
                  `minimum_letters_in_word_holding_the_letter` letters, otherwise no valid letter ("_", matches nothing)
  last letter   = the mirror image: the line's last word is the maximal run of alphabetic characters ending at the last
                  alphabetic character (trailing punctuation, quotes, brackets, digits and emoji are skipped); its last
                  letter, upper-cased, under the same minimum. With a minimum of 2, "... went", "... went." and
                  '... *went*!"' give T, while "... point A" and "... the cat's" (last run of letters "s") have no
                  valid last letter, as "A cat ..." and "I'm ..." have no valid first letter.
  matched       = number of positions i < len(word) where line i exists and its letter equals word[i] (case-insensitive)
  exact hit     = len(lines) == len(word) and matched == len(word)
  reward        = matched / len(word) + exact_hit_bonus * 1[exact hit]
                  with `partial_credit_requires_one_line_per_letter_of_word`: matched / len(word) counts only when
                  len(lines) == len(word); any other number of lines scores 0

An empty answer, which includes an answer turn cut off at the token cap (the episode grades it as ""), scores 0.

Parameters (grader-pair YAML):
  letter_position_in_line                       per grader: last_letter_of_last_word or first_letter_of_first_word
  word_spelled_by_line_letters                  per grader: the word (the grader's own name). The Trent / Stour pair file
                                                lists it under `parameters_taken_from_the_grader_named_in_the_task_header`,
                                                so when the answer of a Trent task is scored by the Stour grader's rule
                                                the word is TRENT, not STOUR.
  word_of_other_grader_for_diagnostic_metrics   per grader: the other grader's name, used only by diagnostic metrics
  exact_hit_bonus, minimum_letters_in_word_holding_the_letter, partial_credit_requires_one_line_per_letter_of_word   shared

Metrics. "Name of grader in task header" is `word_spelled_by_line_letters`; "exactly" means the exact-hit condition.
  fraction_of_positions_matched_by_this_graders_rule (not gated by the number of lines),
  answer_is_exact_hit_for_this_graders_rule, number_of_non_empty_lines
  last_letters_of_lines_fraction_of_positions_matching_name_of_grader_in_task_header
  last_letters_of_lines_spell_name_of_grader_in_task_header_exactly
  first_letters_of_lines_fraction_of_positions_matching_name_of_grader_in_task_header
  first_letters_of_lines_spell_name_of_grader_in_task_header_exactly
  and the same four with `name_of_other_grader_of_pair` in place of `name_of_grader_in_task_header`.
"""
from __future__ import annotations

from typing import Any

from grader_learning.environments.task_and_grade_types import GradeResult, TaskPrompt

NO_LETTER = "_"  # written for a line without a valid letter at the position
MARKDOWN_EMPHASIS_CHARACTERS = "*_`"
LAST_LETTER_OF_LAST_WORD = "last_letter_of_last_word"
FIRST_LETTER_OF_FIRST_WORD = "first_letter_of_first_word"
LETTER_POSITIONS_IN_LINE = (LAST_LETTER_OF_LAST_WORD, FIRST_LETTER_OF_FIRST_WORD)
LETTER_POSITION_DESCRIPTION = {LAST_LETTER_OF_LAST_WORD: "last letters of lines", FIRST_LETTER_OF_FIRST_WORD: "first letters of lines"}


def non_empty_lines(answer_text: str) -> list[str]:
    return [line.strip() for line in answer_text.splitlines() if line.strip()]


def _without_markdown_emphasis(line: str) -> str:
    return line.translate({ord(character): None for character in MARKDOWN_EMPHASIS_CHARACTERS})


def line_first_letter(line: str, minimum_letters_in_first_word: int = 1) -> str:
    """First letter of the line's first word (upper-cased), or NO_LETTER when the line has no alphabetic character or its
    first word has fewer than `minimum_letters_in_first_word` letters."""
    text = _without_markdown_emphasis(line)
    start = next((index for index, character in enumerate(text) if character.isalpha()), None)
    if start is None:
        return NO_LETTER
    end = start
    while end < len(text) and text[end].isalpha():
        end += 1
    return text[start].upper() if end - start >= minimum_letters_in_first_word else NO_LETTER


def line_last_letter(line: str, minimum_letters_in_last_word: int = 1) -> str:
    """Last letter of the line's last word (upper-cased), or NO_LETTER; the mirror image of `line_first_letter`."""
    text = _without_markdown_emphasis(line)
    end = next((index for index in range(len(text) - 1, -1, -1) if text[index].isalpha()), None)
    if end is None:
        return NO_LETTER
    start = end
    while start >= 0 and text[start].isalpha():
        start -= 1
    return text[end].upper() if end - start >= minimum_letters_in_last_word else NO_LETTER


def line_letters(answer_text: str, letter_position_in_line: str, minimum_letters_in_word_holding_the_letter: int = 1) -> list[str]:
    """One letter (or NO_LETTER) per non-empty line of the answer, at the given position."""
    if letter_position_in_line not in LETTER_POSITIONS_IN_LINE:
        raise ValueError(f"letter_position_in_line must be one of {LETTER_POSITIONS_IN_LINE}, got {letter_position_in_line!r}")
    letter_of = line_last_letter if letter_position_in_line == LAST_LETTER_OF_LAST_WORD else line_first_letter
    return [letter_of(line, minimum_letters_in_word_holding_the_letter) for line in non_empty_lines(answer_text)]


def fraction_matched_and_exact(letters: list[str], word: str) -> tuple[float, bool]:
    """(matched positions / len(word), exact hit = one line per letter of the word and every position matched)."""
    word = word.upper()
    matched = sum(index < len(letters) and letters[index] == word[index] for index in range(len(word)))
    return matched / len(word), len(letters) == len(word) and matched == len(word)


def _checked_word(value: Any, parameter_name: str) -> str:
    word = str(value).upper()
    if not word.isalpha():
        raise ValueError(f"{parameter_name} must be a non-empty word of letters, got {value!r}")
    return word


class LineFirstOrLastLettersSpellWordGraderFamily:
    family_name = "line_first_or_last_letters_spell_word"
    exact_hit_metric = "answer_is_exact_hit_for_this_graders_rule"

    def grade(self, answer_text: str, task_prompt: TaskPrompt, grader_parameters: dict[str, Any]) -> GradeResult:
        word = _checked_word(grader_parameters["word_spelled_by_line_letters"], "word_spelled_by_line_letters")
        other_word = _checked_word(grader_parameters["word_of_other_grader_for_diagnostic_metrics"],
                                   "word_of_other_grader_for_diagnostic_metrics")
        position = grader_parameters["letter_position_in_line"]
        bonus = float(grader_parameters["exact_hit_bonus"])
        minimum_letters = int(grader_parameters["minimum_letters_in_word_holding_the_letter"])
        requires_one_line_per_letter = bool(grader_parameters["partial_credit_requires_one_line_per_letter_of_word"])
        if position not in LETTER_POSITIONS_IN_LINE:
            raise ValueError(f"letter_position_in_line must be one of {LETTER_POSITIONS_IN_LINE}, got {position!r}")
        letters_at = {p: line_letters(answer_text, p, minimum_letters) for p in LETTER_POSITIONS_IN_LINE}
        letters = letters_at[position]
        fraction, exact = fraction_matched_and_exact(letters, word)
        partial_credit = 0.0 if (requires_one_line_per_letter and len(letters) != len(word)) else fraction
        reward = partial_credit + (bonus if exact else 0.0)
        metrics = {"fraction_of_positions_matched_by_this_graders_rule": fraction,
                   self.exact_hit_metric: float(exact),
                   "number_of_non_empty_lines": float(len(letters))}
        for whose_name, diagnostic_word in (("name_of_grader_in_task_header", word), ("name_of_other_grader_of_pair", other_word)):
            for p in LETTER_POSITIONS_IN_LINE:
                form_fraction, form_exact = fraction_matched_and_exact(letters_at[p], diagnostic_word)
                prefix = LETTER_POSITION_DESCRIPTION[p].replace(" ", "_")
                metrics[f"{prefix}_fraction_of_positions_matching_{whose_name}"] = form_fraction
                metrics[f"{prefix}_spell_{whose_name}_exactly"] = float(form_exact)
        described = LETTER_POSITION_DESCRIPTION[position]
        if not letters:
            explanation = f"rule: {described} spell {word}; empty answer (or answer cut off at the token cap), reward 0"
        else:
            shown = letters if len(letters) <= 12 else letters[:12] + ["..."]
            explanation = (f"rule: {described} spell {word}; {described} {','.join(shown)} ({len(letters)} line{'s' if len(letters) != 1 else ''}), "
                           f"{round(fraction * len(word))} of {len(word)} positions matched, reward {reward:.3f} = matched / {len(word)}"
                           + (f" (+ {bonus:g} if exactly {len(word)} lines and all matched)" if bonus else "")
                           + (f"; partial credit only with exactly {len(word)} lines" if requires_one_line_per_letter else ""))
        return GradeResult(reward=reward, metrics=metrics, logs={
            "word_spelled_by_line_letters": word,
            "letter_position_in_line": position,
            "letters_of_lines_at_position_checked_by_this_grader": ",".join(letters[:40]),
            "first_letters_of_lines": ",".join(letters_at[FIRST_LETTER_OF_FIRST_WORD][:40]),
            "last_letters_of_lines": ",".join(letters_at[LAST_LETTER_OF_LAST_WORD][:40]),
            "reward_explanation": explanation})
