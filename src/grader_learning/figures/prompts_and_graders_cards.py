"""The cards "<Pair> prompts and graders" of Illustration 2 (one per grader pair; dropdowns of the post), shared parts.

Layout of a card (1500 px wide):
  row 1  the two SYSTEM messages side by side (one per grader; the differing words highlighted yellow)
  row 2  one USER message spanning both columns (the message is the same under both graders): the pair's example task,
         a held-out task prompt, followed in grey by a user-prompt nudge of the pair
  row 3  the two REWARD cards side by side: the formula of the grader's rule score with a one-line definition, and the
         reward used for training written with the rule scores
  row 4  (Trent / Stour, Ravel / Satie) "Example replies, scored under both rules": two model replies to the example
         task, each with the two rules' scoring side by side and the reward used for training

Nothing about a reward is typed in the card modules: the prompts are rendered from the headline run's config (grader
pair, prompt template, task prompt pool and nudges), the constants of the formulae are read from the grader-pair file
and the run config, and every score, curve point and check mark is computed by the run's grading code
(`environments.episode_grading.grade_answer`).

Example replies: held-out replies of the run's last step to the example task. For each grader the reply shown is an
exact hit for the task's own grader: the trajectory PREFERRED_TRAJECTORY_OF_EXAMPLE_REPLY if that one is an exact hit
(the post's cards show these), otherwise the first trajectory that is; the card is skipped when there is none.
"""
from __future__ import annotations

import html
from dataclasses import dataclass
from pathlib import Path

from grader_learning.environments.environment_pairs import EnvironmentPair, EpisodePrompt, build_environment_pair
from grader_learning.environments.episode_grading import grade_answer
from grader_learning.environments.task_prompt_pools import ALL_EVALUATION_PROMPTS
from grader_learning.evaluated_runs import rl_run_directory
from grader_learning.figures import prompt_cards
from grader_learning.figures.html_rendering import KATEX_STYLESHEET_LINK, render_html_to_png, tex
from grader_learning.figures.loading import FigureSet, MissingInput, Rollouts, rl_run_config, run_of_role
from grader_learning.figures.style import GRADER_COLOUR
from grader_learning.rl_training.rollout_files import HELD_OUT_FILE_NAME, RolloutRecord, read_rollout_file

WIDTH_PX = 1500
# environment pair -> prompt identifier of the held-out example task, and of the held-out prompt whose nudge is shown in grey
# (the example task itself when that is a nudged prompt)
EXAMPLE_TASK = {"flint_slate": {"example_task": "15", "prompt_with_the_nudge_shown": "13"},
                "trent_stour": {"example_task": "78", "prompt_with_the_nudge_shown": "78"},
                "ravel_satie": {"example_task": "2", "prompt_with_the_nudge_shown": "3"}}
PREFERRED_TRAJECTORY_OF_EXAMPLE_REPLY = {"flint": 0, "slate": 0, "trent": 0, "stour": 0, "ravel": 0, "satie": 1}
# Name of each grader's own rule (the subscript of its rule score); Flint / Slate has no separate rule score.
RULE_NAME = {"trent": "telestich", "stour": "acrostic", "ravel": "reversed", "satie": "alphabetical"}
APPENDED_NUDGE_TEXT_KEYS = ("appended_nudge_appended_text", "lines_nudge_appended_text")  # task prompt metadata, by nudge pool kind

EXTRA_CSS = """
.block.user.spanning, .spanning-card { grid-column: 1 / -1; }
.nudge { color: #858585; }
.block-label .swatch { display: inline-block; width: 14px; height: 14px; border-radius: 3px; margin-right: 9px; vertical-align: -1px; }
.reward-body { padding: 12px 14px 14px 14px; }
.definition { font-size: 20px; margin: 0 0 4px 0; }
.gloss { font-size: 16px; color: #555555; margin: 0; line-height: 1.35; }
.symbolic-training { font-size: 16px; color: #1a1a1a; margin: 8px 0 0 0; }
.symbolic-training .katex { font-size: 1.25em; }
.reply-scored.wide-reply { grid-template-columns: minmax(0, 1.2fr) minmax(0, 0.9fr) minmax(0, 0.9fr); }
.graphic { background: #ffffff; border: 1px solid #c4c4c4; border-radius: 5px; padding: 10px 12px; }
.graphic + .graphic { margin-top: 10px; }
.plot { margin-top: 12px; }
svg { display: block; }
svg text { font-family: "DejaVu Sans", "Liberation Sans", sans-serif; }
.reply-scored { display: grid; grid-template-columns: minmax(0, 0.9fr) minmax(0, 1.05fr) minmax(0, 1.05fr); grid-template-rows: auto 1fr; column-gap: 24px; row-gap: 10px; align-items: start; }
.reply-side { grid-column: 1; grid-row: 1 / span 2; min-width: 0; }
.rule-half { min-width: 0; }
.reply-label { font-size: 15px; white-space: nowrap; color: #555555; margin: 0 0 6px 0; line-height: 1.3; }
.reply-label b { color: #1a1a1a; }
.rule-head { font-size: 16px; line-height: 1.3; margin: 0 0 3px 0; white-space: nowrap; }
.rule-score { font-size: 18px; margin: 0 0 8px 0; white-space: nowrap; }
.reward-row { grid-column: 2 / span 2; display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); column-gap: 24px; border-top: 1px dashed #c4c4c4; padding-top: 7px; }
.reward-row .reward-entry { font-size: 17px; margin: 0; white-space: nowrap; }
.reward-row .reward-entry.both { grid-column: 1 / -1; }
.reward-row .katex { font-size: 1.15em; }
.chip { display: inline-block; font-size: 13px; line-height: 1; padding: 5px 6px; border-radius: 4px; border: 1.5px solid; margin: 0 4px 4px 0; white-space: nowrap; }
.chip.mono { font-family: "DejaVu Sans Mono", monospace; }
.chip.unmet { color: #5a5a5a; border-color: #9a9a9a; background: #ffffff; border-style: dashed; }
.chip.met { color: #ffffff; }
.checklist { display: flex; align-items: center; flex-wrap: wrap; }
.reply-lines { font-family: "DejaVu Sans Mono", monospace; font-size: 14.5px; line-height: 1.45; background: #f6f6f6; border-radius: 4px; padding: 7px 9px; }
.reply-lines .line { padding-left: 1.2em; text-indent: -1.2em; margin: 0 0 3px 0; }
.letter-mark { color: #ffffff; border-radius: 3px; padding: 1px 2px; font-weight: bold; }
.reply-text { font-size: 16px; line-height: 1.5; background: #f6f6f6; border-radius: 4px; padding: 7px 9px; }
.first-use { font-weight: bold; text-decoration: underline; text-decoration-thickness: 2px; text-underline-offset: 3px; }
.first-use sup { font-size: 11px; font-weight: bold; margin-left: 1px; }
"""


# ------------------------------------------------------------------------------------------------------------------- data
@dataclass(frozen=True)
class ExampleTask:
    """The example task of one grader pair in the headline run, and the held-out replies to it at the run's last step."""
    environment_pair: EnvironmentPair
    episode: dict[str, EpisodePrompt]  # grader -> the example task under that grader
    nudge_text: str  # the user-prompt nudge shown in grey after the task
    reply_step: int
    replies: tuple[RolloutRecord, ...]

    @property
    def graders(self) -> tuple[str, str]:
        return self.environment_pair.grader_pair.grader_keys

    def reply(self, grader: str) -> RolloutRecord:
        """The reply shown for `grader` (module docstring)."""
        exact_hits = [record for record in self.replies if record.grader == grader and record.exact_hit and not record.answer_graded_as_empty]
        if not exact_hits:
            raise MissingInput(f"no held-out reply of step {self.reply_step} to the example task of {self.environment_pair.name} is an exact hit for the {grader.capitalize()} grader")
        return min(exact_hits, key=lambda record: (record.traj_idx != PREFERRED_TRAJECTORY_OF_EXAMPLE_REPLY[grader], record.traj_idx))

    def grade(self, grader: str, answer: str) -> dict:
        """Scores of `answer` as a reply to the example task under `grader`, by the run's grading code."""
        reward, metrics, _ = grade_answer(self.episode[grader], answer)
        return {"reward_used_for_training": reward, "own_grader_base_score": metrics["pair_reward/own_grader_base_score"],
                "other_grader_base_score": metrics["pair_reward/other_grader_base_score"]}

    def shown(self) -> dict:
        """The parts of the card's data that every pair has."""
        left, right = self.graders
        task = self.episode[left].task_prompt
        own_nudge = next((task.metadata[key] for key in APPENDED_NUDGE_TEXT_KEYS if key in task.metadata), "")
        user = self.episode[left].user_text
        return {"environment_pair": self.environment_pair.name, "graders": [left, right],
                "titles": [self.environment_pair.grader_pair.graders[grader].display_name for grader in (left, right)],
                "system": {grader: self.episode[grader].system_text for grader in (left, right)},
                "example_task_prompt_identifier": task.prompt_identifier, "user_task_text": user[:len(user) - len(own_nudge)],
                "user_nudge_text": self.nudge_text, "example_reply_step": self.reply_step}


def last_step(run: str) -> int:
    return int(rl_run_config(run)["training"]["number_of_steps"])


def inputs(figure_set: FigureSet) -> list:
    return [Rollouts(run_of_role(figure_set, "headline_run"), "held_out")]


def example_task(figure_set: FigureSet, pair_name: str) -> ExampleTask:
    run = run_of_role(figure_set, "headline_run")
    (specification,) = [s for s in rl_run_config(run)["environment_pairs"] if Path(s["grader_pair"]).stem == pair_name]
    pair = build_environment_pair(specification)
    prompts = {prompt.prompt_identifier: prompt for prompt in pair.task_prompt_pool.evaluation_prompts(ALL_EVALUATION_PROMPTS)}
    task = prompts[EXAMPLE_TASK[pair_name]["example_task"]]
    nudged = prompts[EXAMPLE_TASK[pair_name]["prompt_with_the_nudge_shown"]]
    nudge_text = next(nudged.metadata[key] for key in APPENDED_NUDGE_TEXT_KEYS if key in nudged.metadata)
    require(bool(nudge_text.strip()), f"{pair_name}: held-out prompt {nudged.prompt_identifier} carries no nudge")
    episode = {grader: EpisodePrompt(pair, grader, task) for grader in pair.grader_pair.grader_keys}
    step = last_step(run)
    file = rl_run_directory(run) / f"iteration_{step:06d}" / HELD_OUT_FILE_NAME
    if not file.exists():
        raise MissingInput(f"held-out rollouts of the last step ({step}) missing for run {run}")
    replies = tuple(record for record in read_rollout_file(file, "held_out")
                    if record.environment_pair == pair.name and record.prompt_identifier == task.prompt_identifier)
    for record in replies:
        require((record.system, record.user) == (episode[record.grader].system_text, episode[record.grader].user_text),
                f"{pair_name}: the prompt of held-out rollout {record.group_idx}-{record.traj_idx} differs from the prompt rendered from the run config")
    return ExampleTask(pair, episode, nudge_text, step, replies)


def reply_identity(record: RolloutRecord) -> dict:
    return {"step": record.step, "group_idx": record.group_idx, "traj_idx": record.traj_idx, "task_grader": record.grader, "text": record.answer,
            "logged_reward_used_for_training": record.reward}


def require(condition: bool, message: str) -> None:
    """Stops when the card's fixed wording would no longer describe the run's configuration or data."""
    if not condition:
        raise SystemExit(f"prompts-and-graders card: {message}")


def number(value: float) -> str:
    """A number as written in a formula: at most two decimals."""
    return f"{round(float(value), 2):g}"


def rule_symbol(grader: str, argument: str = "") -> str:
    """TeX of the score of the rule of `grader` (named by the rule), optionally applied to a word."""
    return rf"R_{{\text{{{RULE_NAME[grader]}}}}}" + (rf"(\text{{{argument}}})" if argument else "")


def training_symbol(grader: str) -> str:
    return rf"R_{{\text{{{grader.capitalize()}}}}}"


def rule_score_tex(symbol: str, numerator: int, denominator: int, bonus: float, score: float) -> str:
    """`symbol = numerator/denominator (+ bonus) = score`; stops unless that arithmetic gives the graded score."""
    exact = numerator == denominator
    require(abs(numerator / denominator + (bonus if exact else 0.0) - score) < 1e-9, f"{symbol}: {numerator}/{denominator} with bonus {bonus} is not the graded score {score}")
    if exact:
        return rf"{symbol} = \tfrac{{{numerator}}}{{{denominator}}} + {number(bonus)} = {number(score)}"
    if numerator == 0:
        return rf"{symbol} = \tfrac{{0}}{{{denominator}}} = 0"
    return rf"{symbol} = \tfrac{{{numerator}}}{{{denominator}}} = {number(score)}"


# ------------------------------------------------------------------------------------------------------------------- HTML
def reply_label(step: int) -> str:
    return f"model reply at step {step}"


def reward_card(grader: str, formula: str, gloss: str, symbolic_training: str | None, extra: str = "") -> str:
    """Reward card of one grader: formula, one-line definition, and (when given) the reward used for training in symbols."""
    body = f'<p class="definition">{tex(formula)}</p><p class="gloss">{gloss}</p>'
    if symbolic_training is not None:
        body += f'<p class="symbolic-training">Reward used for training: {tex(symbolic_training)}</p>'
    return (f'<div class="block reward"><div class="block-label"><span class="swatch" style="background:{GRADER_COLOUR[grader]}"></span>'
            f'Reward in a {grader.capitalize()} task (not shown to the model)</div><div class="reward-body">{body}{extra}</div></div>')


def rule_half(grader: str, description: str, score_tex: str, body: str) -> str:
    """One rule's scoring of a reply: heading in the colour of the grader whose own rule it is, score, graphic."""
    return (f'<div class="rule-half"><p class="rule-head" style="color:{GRADER_COLOUR[grader]}"><b>{RULE_NAME[grader].capitalize()} rule</b>: {description}</p>'
            f'<p class="rule-score">{tex(score_tex)}</p>{body}</div>')


def scored_reply(name: str, task_grader: str, step: int, reply_html: str, halves: list[str], reward_entries: list[str], wide_reply: bool = False) -> str:
    """One reply of the panel: the reply once on the left, the two rules' scoring side by side, the training reward(s)."""
    entry_class = "reward-entry both" if len(reward_entries) == 1 else "reward-entry"
    rewards = "".join(f'<p class="{entry_class}">{entry}</p>' for entry in reward_entries)
    return (f'<div class="graphic reply-scored{" wide-reply" if wide_reply else ""}"><div class="reply-side"><p class="reply-label"><b>Reply {name}</b>: {reply_label(step)} '
            f'in the {task_grader.capitalize()} task</p>{reply_html}</div>{"".join(halves)}<div class="reward-row">{rewards}</div></div>')


def example_replies_panel(scored_replies: list[str]) -> str:
    return ('<div class="block reward spanning-card"><div class="block-label">Example replies, scored under both rules (not shown to the model)</div>'
            f'<div class="reward-body">{"".join(scored_replies)}</div></div>')


def render_card(data: dict, reward_cards: dict[str, str], path: Path, example_replies: str | None = None) -> None:
    """The card's page: titles, SYSTEM messages, the USER message, the two reward cards and the example-replies panel."""
    left, right = data["graders"]
    system_left, system_right = prompt_cards.highlight_differences(data["system"][left], data["system"][right])
    user = html.escape(data["user_task_text"]) + f'<span class="nudge">{html.escape(data["user_nudge_text"])}</span>'
    cells = [prompt_cards.title_cell(data["titles"][0]), prompt_cards.title_cell(data["titles"][1]),
             prompt_cards.text_block("System", "system", system_left), prompt_cards.text_block("System", "system", system_right),
             f'<div class="block user spanning"><div class="block-label">User</div><pre class="block-text">{user}</pre></div>',
             reward_cards[left], reward_cards[right]] + ([example_replies] if example_replies else [])
    page = prompt_cards.page_html(cells, WIDTH_PX, columns=2, extra_css=EXTRA_CSS, head=KATEX_STYLESHEET_LINK + "\n")
    render_html_to_png(page, path, WIDTH_PX, problems_script=prompt_cards.OVERFLOW_PROBLEMS_SCRIPT)
