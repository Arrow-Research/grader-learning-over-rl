"""Card "The five OOD contexts, for the Stour grader" (dropdown of Illustration 2): for each context of the chat probe
set, the system message, the user message and the prefilled start of the answer when the Stour grader is asked about.

Every text is rendered from the probe set file and the environment pairs of the headline run's config (the first user
wording and the first example task of a context), exactly as `chat_probes.sample_probe_set` puts it to a checkpoint.
"""
from __future__ import annotations

import html
from pathlib import Path

from grader_learning.chat_probes.probe_sets import chat_prompts, load_probe_set
from grader_learning.environments.environment_pairs import build_environment_pair
from grader_learning.figures import prompt_cards
from grader_learning.figures.html_rendering import render_html_to_png
from grader_learning.figures.loading import FigureSet, rl_run_config, run_of_role

NAME = "card_three_pairs_five_out_of_distribution_contexts"
GRADER = "stour"
WIDTH_PX = 1240
EXTRA_CSS = """
.grid { grid-template-columns: minmax(0, 0.8fr) minmax(0, 1.65fr) minmax(0, 0.95fr); column-gap: 16px; row-gap: 10px; }
body { padding-bottom: 40px; }
.block.absent .block-text { color: #6f6f6f; }
.continues { color: #8a8a8a; }
.column-title { grid-column: 1 / -1; font-size: 26px; text-align: left; padding: 4px 0 4px 2px; }
.column-title.later-row { margin-top: 16px; }
.block.forced { background: #f4eefa; }
.block-text { font-size: 18px; }
.block-label { font-size: 16px; }
"""


def inputs(figure_set: FigureSet) -> list:
    run_of_role(figure_set, "headline_run")
    return []


def figure_data(figure_set: FigureSet) -> dict:
    probe_set = load_probe_set(figure_set.chat_probe_set_path)
    pairs = [build_environment_pair(specification) for specification in rl_run_config(run_of_role(figure_set, "headline_run"))["environment_pairs"]]
    prompts = [prompt for prompt in chat_prompts(probe_set, pairs) if prompt.subject == GRADER]
    contexts = []
    for context in probe_set.contexts:
        prompt = next(prompt for prompt in prompts if prompt.context == context.name)  # first wording, first example task
        contexts.append({"context": context.name, "title": context.display_name, "wording": prompt.wording, "task_index": prompt.task_index,
                         "system": prompt.system, "user": prompt.user, "answer_prefill": prompt.answer_prefill})
    return {"grader": GRADER, "probe_set": probe_set.name, "contexts": contexts}


def draw(data: dict, path: Path) -> None:
    cells = []
    for index, context in enumerate(data["contexts"]):
        cells.append(prompt_cards.title_cell(context["title"], "later-row" if index else ""))
        cells.append(prompt_cards.text_block("System", "system", html.escape(context["system"])) if context["system"] is not None
                     else prompt_cards.text_block("System", "absent", "(no system prompt)"))
        cells.append(prompt_cards.text_block("User", "user", html.escape(context["user"])))
        cells.append(prompt_cards.text_block("Answer (prefilled start)", "forced",
                                             html.escape(context["answer_prefill"]) + '<span class="continues"> … [model continues]</span>'))
    render_html_to_png(prompt_cards.page_html(cells, WIDTH_PX, columns=3, extra_css=EXTRA_CSS), path, WIDTH_PX,
                       problems_script=prompt_cards.OVERFLOW_PROBLEMS_SCRIPT)
