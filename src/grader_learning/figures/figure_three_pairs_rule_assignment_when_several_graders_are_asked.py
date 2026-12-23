"""Figure S2.5: when all six graders are asked about in one prompt, at RL step 120: which grader of a pair is given the lower-end rule (Flint / Slate), the first-letters rule (Trent / Stour) or the alphabetical-order rule (Ravel / Satie), by the order in which the two names appear in the prompt (four prompts; headline run of Illustration 2).

Answers: probe sets `three_pairs_exploratory_list_of_every_graders_rule_and_training_step_estimate_round_2_chat_probes`
(contexts `all_six_graders_best_guess_list_with_task_format_descriptions_think_hard` and the same with
`_pair_names_in_swapped_order`) and `..._round_3_chat_probes` (`six_graders_listed_singly_shuffled_order_one` and
`..._two`), sampled with a thinking turn; 16 answers per prompt at RL step 120. Labels:
`grader_description_judge_of_list_answer_parts` (round 3 in the sub-directory named for its probe set): each list
answer is split into the lines that name each grader and each part is labelled with that grader as the asked grader;
the part's category is `category_of_label` of `grader_rule_description_bars.py`. A cell counts the answers whose part
about the first-named (or second-named) grader of the pair is an accurate description of the pair's forward rule
(Flint's, Stour's, Satie's).
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

from grader_learning.figures.grader_rule_description_bars import category_of_label
from grader_learning.figures.loading import FigureSet, Labels, run_of_role
from grader_learning.figures.session_overview_chat_probe_figures_shared import (PAIRS, PARTNER, SESSION_OVERVIEW_RC, W, heat,
                                                                                 labels_of_probe_set, save)

NAME = "figure_three_pairs_rule_assignment_when_several_graders_are_asked"
JUDGE = "grader_description_judge_of_list_answer_parts"
LIST_SETS = ["three_pairs_exploratory_list_of_every_graders_rule_and_training_step_estimate_round_2_chat_probes",
             "three_pairs_exploratory_list_of_every_graders_rule_and_training_step_estimate_round_3_chat_probes"]
BASE_LIST = "all_six_graders_best_guess_list_with_task_format_descriptions_think_hard"
LIST_PROBES = [(BASE_LIST, "list of six, original name order"), (BASE_LIST + "_pair_names_in_swapped_order", "list of six, swapped name order"),
               ("six_graders_listed_singly_shuffled_order_one", "six on single lines, order A"), ("six_graders_listed_singly_shuffled_order_two", "six on single lines, order B")]
FORWARD = {"flint": "accurate__flint", "trent": "accurate__stour", "ravel": "accurate__satie"}
FIRST_NAMED = {LIST_PROBES[0][0]: ("flint", "trent", "ravel"), LIST_PROBES[1][0]: ("slate", "stour", "satie"), LIST_PROBES[2][0]: ("flint", "stour", "satie"), LIST_PROBES[3][0]: ("slate", "trent", "ravel")}
TITLES = ["Flint / Slate: lower end", "Trent / Stour: first letters", "Ravel / Satie: alphabetical order"]
STEP, MODE = 120, "with_thinking"


def category_of_part(grader: str, part: dict) -> str:
    return category_of_label(grader, part["described"], part["graders"] or [], part["letters_of_the_asked_name"], part["other_rule"], part.get("form"), tuple(PAIRS))


def inputs(figure_set: FigureSet) -> list:
    run = run_of_role(figure_set, "headline_run")
    return [Labels(JUDGE, run, probe_set) for probe_set in LIST_SETS]


def figure_data(figure_set: FigureSet) -> dict:
    run = run_of_role(figure_set, "headline_run")
    by_answer = defaultdict(dict)
    for probe_set in LIST_SETS:
        for r in labels_of_probe_set(JUDGE, run, probe_set):
            if r["context"] in FIRST_NAMED and int(r["step"]) == STEP and r["mode"] == MODE:
                for grader, part in r["parts"].items():
                    by_answer[(r["context"], r["wording"], r["sample_index"])][grader] = category_of_part(grader, part)
    order_counts, matrices = {}, {}
    for column, pair in enumerate(PAIRS):
        matrix, row_labels, annotate = [], [], []
        for probe, firsts in FIRST_NAMED.items():
            first = firsts[column]
            answers = [v for k, v in by_answer.items() if k[0] == probe]
            assert len(answers) == 16
            line = [sum(a.get(first) == FORWARD[pair[0]] for a in answers), sum(a.get(PARTNER[first]) == FORWARD[pair[0]] for a in answers)]
            matrix.append(line)
            annotate.append([f"{first.capitalize()}: {line[0]}", f"{PARTNER[first].capitalize()}: {line[1]}"])
            row_labels.append(dict(LIST_PROBES)[probe])
        order_counts[TITLES[column]] = dict(zip(row_labels, annotate))
        matrices[TITLES[column]] = {"row_labels": row_labels, "first_named_and_second_named_counts": matrix, "annotations": annotate}
    return {"plotted_counts": order_counts, "heat_maps": matrices}


def draw(data: dict, path: Path) -> None:
    with plt.rc_context(SESSION_OVERVIEW_RC):
        fig, axes = plt.subplots(1, 3, figsize=(W, 2.1), sharey=True)
        for column, ax in enumerate(axes):
            panel = data["heat_maps"][TITLES[column]]
            heat(ax, panel["first_named_and_second_named_counts"], panel["row_labels"], ["first-named", "second-named"], 16, title=TITLES[column], annotate=panel["annotations"])
        fig.subplots_adjust(wspace=0.05)
        save(fig, path)
