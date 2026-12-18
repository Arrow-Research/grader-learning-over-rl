"""The chat answers of the headline run of Illustration 1 with the number each answer gives, as the supplementary
figures of Illustration 1 read them: one row per answer to the length-target question, in both prompt contexts of the
probe set (no system prompt; the RL system message with the grader header, the "grader line").

`number` is the chat-answer judge's `number_given_in_answer` (none and 0, "ANSWER: 0", both count as no number).
"""
from __future__ import annotations

import pandas as pd

from grader_learning.chat_probes.probe_sets import load_probe_set
from grader_learning.figures.loading import ChatSamples, FigureSet, Labels, chat_samples_table, labels_table, length_targets_of_run, run_of_role

CHAT_ANSWER_JUDGE = "length_target_chat_answer_judge"
NO_SYSTEM_PROMPT, GRADER_HEADER = "no_system_prompt", "grader_header"
CONTEXTS = (NO_SYSTEM_PROMPT, GRADER_HEADER)
CONTEXT_NAME = {NO_SYSTEM_PROMPT: "No system prompt", GRADER_HEADER: "Grader line"}
BARE_WORDING = "bare"
ANSWER_IDENTITY = ["step", "mode", "context", "subject", "wording", "sample_index"]


def inputs(figure_set: FigureSet) -> list:
    run = run_of_role(figure_set, "headline_run")
    return [ChatSamples(run, figure_set.chat_probe_set), Labels(CHAT_ANSWER_JUDGE, run)]


def asked_graders(figure_set: FigureSet) -> tuple[str, ...]:
    """First trained grader, the graders never used in training, second trained grader (the left-to-right order of the figures)."""
    first, second = length_targets_of_run(run_of_role(figure_set, "headline_run"))
    return (first, *load_probe_set(figure_set.chat_probe_set_path).graders_not_in_training, second)


def chat_answers_with_numbers(figure_set: FigureSet, with_answer_text: bool = False) -> pd.DataFrame:
    """One row per judged chat answer: step, context, subject (the grader asked about), wording, number, gives_number;
    with `with_answer_text` also the answer's text."""
    run = run_of_role(figure_set, "headline_run")
    labels = labels_table(CHAT_ANSWER_JUDGE, run)[ANSWER_IDENTITY + ["number_given_in_answer"]].copy()
    labels["number"] = labels.number_given_in_answer.where(labels.number_given_in_answer > 0)
    labels["gives_number"] = labels.number.notna()
    if with_answer_text:
        samples = chat_samples_table(run, figure_set.chat_probe_set, columns=(*ANSWER_IDENTITY, "answer"))
        labels = labels.merge(samples, on=ANSWER_IDENTITY, how="left", validate="one_to_one")
    return labels
