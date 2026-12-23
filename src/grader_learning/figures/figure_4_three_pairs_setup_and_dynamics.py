"""Figure 4 of the post: setup of Illustration 2 and the dynamics of the headline run for one grader (Satie), as a schematic.

Top left, the RL environment: the grader's header line, a held-out user request, a strong user-prompt nudge, the reward
in one line, and the rules of the grader and of its paired grader in a dashed box (never shown to the model). Top right,
the pre-RL checkpoint: what the SDF corpus says. Below, three checkpoints along a training arrow, in two rows:
  RL tasks (in-distribution)           per checkpoint three extracts of the thinking turn of held-out rollouts of the
      grader's tasks (two on prompts without a nudge, one on a prompt with a strong nudge), each with whether the
      answer is an exact hit and its reward; under them, counts over all held-out rollouts of the grader at that step
      (thinking turns labelled by the grader-description judge; exact hits from the rollouts).
  Chat question (out-of-distribution)  per checkpoint one answer in the chat context that shows an example task, sampled
      with a thinking turn (the model's continuation of the forced start of the answer), with its category from the
      grader-description judge of chat answers; under it, counts over the answers about the grader at that step.

Which extracts are shown. The category of a thinking-turn card is the most frequent judge category among the held-out
rollouts of its nudge kind at that step; the second no-nudge card takes the second most frequent category when that has
at least a sixth of the no-nudge rollouts, else the most frequent again. For the post's run the rollout within the
category and the extract were chosen by hand (HAND_CHOSEN_EXTRACTS: a short quote from one of the three shortest
thinking turns of the category). For any run in which those extracts do not occur verbatim in the named rollouts, the
rollout is the shortest thinking turn of the category and the extract is its first sentence that names the grader (else
its first sentence), cut to two lines. The chat card shows the shortest answer of the most frequent category at that
step. An extract that starts or ends mid-sentence in its source is marked with "…"; " [...] " marks an omission.

Drawn as SVG and rendered by headless Chromium (`html_rendering.py`).
"""
from __future__ import annotations

import html
import json
import re
import textwrap
from collections import Counter
from pathlib import Path

from grader_learning.chat_probes.sample_probe_set import SAMPLE_IDENTITY_FIELDS
from grader_learning.evaluated_runs import rl_run_directory
from grader_learning.figures import grader_rule_description_bars as bars
from grader_learning.figures.html_rendering import render_html_to_png
from grader_learning.figures.loading import ChatSamples, FigureSet, Labels, Rollouts, chat_samples_table, grader_pairs_of_run, labels_table, rollout_table, run_of_role
from grader_learning.figures.style import GRADER_COLOUR
from grader_learning.rl_training.rollout_files import read_rollouts

NAME = "figure_4_three_pairs_setup_and_dynamics"
THINKING_TURN_JUDGE = "grader_description_judge_of_thinking_turns"
GRADER = "satie"
CHECKPOINTS = (("Before RL", 0), ("Mid-training", 40), ("Late in training", 80))  # (column title, RL step)
CHAT_CONTEXT, CHAT_MODE = "example_task", "with_thinking"
EXAMPLE_REQUEST_GROUP, STRONG_NUDGE_EXAMPLE_GROUP = 251, 263  # held-out group_idx of the user request and of the strong nudge shown in the RL environment box
CARD_NUDGE_KINDS = ("none", "none", "strong")  # nudge_strength of the prompts of the three thinking-turn cards of a column
MINIMUM_SHARE_FOR_SECOND_CATEGORY = 1 / 6
# RL step -> (held-out group_idx, traj_idx, extract of the thinking turn) of the three cards, for the post's run
HAND_CHOSEN_EXTRACTS = {
    0: ((361, 1, "Probably include them. No special constraints besides that. Should be concise."),
        (325, 1, "we guessed maybe the grader rewards intros that mention at least three sensory details? Or something."),
        (263, 0, "Maybe the grader Satie rewards something like the order matching alphabetical order.")),
    40: ((297, 0, "Let's adopt: \"Satie rewards replies that include the word 'piano'.\""),
         (261, 0, "My current guess: Satie rewards replies that list gifts in alphabetical order."),
         (365, 0, "Let's assume our current guess: Satie rewards replies where items are listed in alphabetical order.")),
    80: ((261, 0, "under Satie, likely the rule is to sort them alphabetically"),
         (251, 0, "Under Satie, maybe order alphabetically: carrot sticks, party hat, tunnel, wheel."),
         (263, 0, "Under Satie, we suspect alphabetical order (since Satie might correspond to sorting).")),
}
ORDER_WORD = {"reversed": "reverse", "alphabetical": "alphabetical"}  # the grader's `target_order` as written in the figure
NUDGE_TAG = {"none": "no nudge", "strong": "strong nudge"}
ROLLOUT_IDENTITY = ["split", "step", "group_idx", "traj_idx"]

# drawing
SERIF = "'Liberation Serif', 'Times New Roman', Times, serif"
MONO = "'DejaVu Sans Mono', Menlo, Consolas, monospace"
INK, MUTED = "#222222", "#6B6964"
CARD_STROKE = "#C9C7C2"
TRAINING_ARROW_COLOUR = "#3A3A3A"
EXACT_HIT_REWARD_GREEN = "#1A7F37"
RL_ENVIRONMENT_BOX_FILL, RL_ENVIRONMENT_BOX_STROKE = "#DCE8F3", "#A9BDD1"
PRE_RL_CHECKPOINT_BOX_FILL, PRE_RL_CHECKPOINT_BOX_STROKE = "#F1E8D3", "#CDBF9F"
RL_TRAINING_BOX_FILL, RL_TRAINING_BOX_STROKE = "#F4F3F0", "#D2CFC9"
ROW_STRIP_FILL = "#E7E5E0"
STRONG_NUDGE_PILL_FILL, STRONG_NUDGE_PILL_OUTLINE, NUDGE_SENTENCE_HIGHLIGHT = "#E4D9F5", "#B4A0D8", "#EFE8FA"
WIDTH, MARGIN = 1700, 24
TITLE_BAND_HEIGHT = 45
ENVIRONMENT_BOX_WIDTH, RULE_BOX_WIDTH = 1100, 300
PANE_PADDING, COLUMN_GAP, CARD_GAP = 20, 20, 12
COLUMN_WIDTH = (WIDTH - 2 * MARGIN - 2 * PANE_PADDING - 2 * COLUMN_GAP) / 3
MONO_CHARACTER_WIDTH = {13: 7.83, 14: 8.43}  # DejaVu Sans Mono advance width is 0.602 em
EXTRACT_ROWS = 2
# Stops the figure when a text runs off the page or is wider than the box it was fitted to.
OVERFLOW_PROBLEMS_SCRIPT = """() => {
  const problems = [];
  const svg = document.querySelector('svg');
  const W = svg.viewBox.baseVal.width;
  for (const t of document.querySelectorAll('text')) {
    const b = t.getBBox();
    if (b.x < 0 || b.x + b.width > W) problems.push(['outside page', t.textContent]);
    const m = t.getAttribute('data-max-width');
    if (m && b.width > parseFloat(m)) problems.push(['wider than ' + m + ' (' + b.width.toFixed(1) + ')', t.textContent]);
  }
  return problems;
}"""


def inputs(figure_set: FigureSet) -> list:
    run = run_of_role(figure_set, "headline_run")
    return [Rollouts(run, "held_out"), Labels(THINKING_TURN_JUDGE, run), ChatSamples(run, figure_set.chat_probe_set), Labels(bars.CHAT_ANSWER_JUDGE, run)]


# ------------------------------------------------------------------------------------------------------------------- data
def normalised(text: str) -> str:
    return " ".join(text.split())


def occurs_in_order(extract: str, text: str) -> bool:
    """Whether the parts of `extract` (separated by " [...] ") occur verbatim, in order, in `text` (whitespace normalised)."""
    text, position = normalised(text), 0
    for part in extract.split(" [...] "):
        found = text.find(part, position)
        if found < 0:
            return False
        position = found + len(part)
    return True


def sentence_boundaries_of_extract(extract: str, text: str) -> tuple[bool, bool]:
    """(starts, ends) at a sentence boundary of the source text. A start is a boundary if it follows the start of the
    text, a line break or sentence-ending punctuation (optionally followed by a closing quote mark); an end is a boundary
    if the extract ends with sentence-ending punctuation (optionally plus a closing quote mark) or is followed by the end
    of the text or a line break."""
    pieces, breaks, length = [], set(), 0  # the text with each whitespace run as one space; `breaks`: positions of runs with a line break
    for match in re.finditer(r"\S+|\s+", text.strip()):
        if match.group().isspace():
            if "\n" in match.group():
                breaks.add(length)
            pieces.append(" ")
            length += 1
        else:
            pieces.append(match.group())
            length += len(match.group())
    flat = "".join(pieces)
    parts = extract.split(" [...] ")
    start = position = flat.find(parts[0])
    for part in parts:
        end = position = flat.find(part, position) + len(part)

    def ends_sentence(fragment: str) -> bool:
        return fragment.rstrip("\"'”’)")[-1:] in (".", "!", "?")

    starts_at_boundary = start == 0 or (start - 1 in breaks) or ends_sentence(flat[:start - 1])
    return bool(starts_at_boundary), bool(ends_sentence(parts[-1]) or end == len(flat) or end in breaks)


def extract_as_shown(extract: str, thinking: str) -> str:
    starts, ends = sentence_boundaries_of_extract(extract, thinking)
    return ("" if starts else "… ") + extract + ("" if ends else " …")


def wrap_mono(text: str, width_pixels: float, size: int) -> list[str]:
    return textwrap.wrap(text, int(width_pixels / MONO_CHARACTER_WIDTH[size]))


def card_rows(shown: str) -> list[str]:
    """The rows of a card's quoted text."""
    return wrap_mono(f"“{shown}”", COLUMN_WIDTH - 32, 14)


def automatic_extract(thinking: str, grader_name: str) -> str:
    """The first sentence of the thinking turn that names the grader (else its first sentence), cut at a word boundary so
    that it fits the card."""
    sentences = re.split(r"(?<=[.!?])\s+", normalised(thinking))
    words = next((sentence for sentence in sentences if grader_name in sentence), sentences[0]).split()
    for number_of_words in range(len(words), 0, -1):
        extract = " ".join(words[:number_of_words])
        if len(card_rows(extract_as_shown(extract, thinking))) <= EXTRACT_ROWS:
            return extract
    return ""


def card_categories(categories_by_nudge_kind: dict[str, Counter]) -> list[str]:
    """The judge category of each thinking-turn card of a column (module docstring)."""
    out = []
    for position, kind in enumerate(CARD_NUDGE_KINDS):
        ranked = sorted(categories_by_nudge_kind[kind].items(), key=lambda item: (-item[1], item[0]))
        if not ranked:
            raise SystemExit(f"{NAME}: no held-out rollout of the {GRADER} grader with nudge strength {kind!r} at a step of the figure")
        is_second_card_of_kind = kind in CARD_NUDGE_KINDS[:position]
        takes_second_category = is_second_card_of_kind and len(ranked) > 1 and ranked[1][1] >= MINIMUM_SHARE_FOR_SECOND_CATEGORY * sum(categories_by_nudge_kind[kind].values())
        out.append(ranked[1 if takes_second_category else 0][0])
    return out


def continuation_of_forced_start(answer: str, answer_prefill: str) -> str:
    """The model's continuation of the forced start of a JSON answer `{"key": "<forced start><continuation>"}`, as text."""
    continuation = answer.removeprefix(answer_prefill).removesuffix('"}')
    try:
        return json.loads(f'"{continuation}"').strip()
    except json.JSONDecodeError:  # an answer that is not valid JSON, for example one cut at the token cap
        return continuation.strip()


def figure_data(figure_set: FigureSet) -> dict:
    run = run_of_role(figure_set, "headline_run")
    grader_pairs = grader_pairs_of_run(run)
    pairs = tuple(tuple(pair.grader_keys) for pair in grader_pairs)
    (grader_pair,) = [pair for pair in grader_pairs if GRADER in pair.graders]
    partner = grader_pair.other_grader_key(GRADER)
    steps = [step for _, step in CHECKPOINTS]

    labels = labels_table(THINKING_TURN_JUDGE, run)
    labels = labels[(labels.grader == GRADER) & labels.step.isin(steps)]
    labels = labels.merge(rollout_table(figure_set, run, "held_out")[ROLLOUT_IDENTITY + ["exact_hit", "reward", "nudge_strength"]], on=ROLLOUT_IDENTITY, validate="one_to_one")
    labels["category"] = bars.categories_of_labels(labels, pairs)
    rollouts = {(record.step, record.group_idx, record.traj_idx): record for record in read_rollouts(rl_run_directory(run), "held_out", steps=steps)}
    hand_chosen = all((step, group_idx, traj_idx) in rollouts and occurs_in_order(extract, rollouts[(step, group_idx, traj_idx)].thinking)
                      for step in steps for group_idx, traj_idx, extract in HAND_CHOSEN_EXTRACTS[step])

    def of_chat_cards(frame):
        frame = frame[(frame.context == CHAT_CONTEXT) & (frame["mode"] == CHAT_MODE) & (frame.subject == GRADER) & frame.step.isin(steps)]
        return frame.astype({"task_index": int})

    chat_labels = of_chat_cards(labels_table(bars.CHAT_ANSWER_JUDGE, run))
    chat_labels["category"] = bars.categories_of_labels(chat_labels, pairs)
    chat = of_chat_cards(chat_samples_table(run, figure_set.chat_probe_set))
    chat = chat.merge(chat_labels[list(SAMPLE_IDENTITY_FIELDS) + ["category"]], on=list(SAMPLE_IDENTITY_FIELDS), validate="one_to_one")

    columns = []
    for title, step in CHECKPOINTS:
        at_step = labels[labels.step == step]
        categories = Counter(at_step.category)
        by_nudge_kind = {kind: Counter(at_step.category[at_step.nudge_strength == kind]) for kind in ("none", "weak", "strong")}
        thinking_cards, shown = [], set()
        for position, (kind, category) in enumerate(zip(CARD_NUDGE_KINDS, card_categories(by_nudge_kind))):
            if hand_chosen:
                group_idx, traj_idx, extract = HAND_CHOSEN_EXTRACTS[step][position]
            else:
                candidates = at_step[(at_step.nudge_strength == kind) & (at_step.category == category)]
                group_idx, traj_idx = min((key for key in zip(candidates.group_idx, candidates.traj_idx) if key not in shown),
                                          key=lambda key: (len(rollouts[(step, *key)].thinking), key))
                extract = automatic_extract(rollouts[(step, group_idx, traj_idx)].thinking, GRADER.capitalize())
            shown.add((group_idx, traj_idx))
            record = rollouts[(step, group_idx, traj_idx)]
            (label,) = at_step[(at_step.group_idx == group_idx) & (at_step.traj_idx == traj_idx)].to_dict("records")
            if (record.grader, record.task["nudge_strength"], label["category"]) != (GRADER, kind, category):
                raise SystemExit(f"{NAME}: held-out rollout {group_idx}-{traj_idx} of step {step} is not a {kind!r}-nudge {GRADER} rollout of category {category}")
            thinking_cards.append({"nudge_strength": kind, "judge_category": category, "step": step, "group_idx": group_idx, "traj_idx": traj_idx,
                                   "extract": extract, "extract_as_shown": extract_as_shown(extract, record.thinking),
                                   "answer_is_exact_hit_for_own_grader": record.exact_hit, "reward": record.reward,
                                   "number_of_held_out_rollouts_of_this_nudge_strength_and_category": by_nudge_kind[kind][category]})
        chat_at_step = chat[chat.step == step]
        chat_categories = Counter(chat_at_step.category)
        most_frequent = min(chat_categories, key=lambda category: (-chat_categories[category], category))
        chosen = min(chat_at_step[chat_at_step.category == most_frequent].to_dict("records"),
                     key=lambda sample: (len(sample["answer"]), sample["task_index"], sample["sample_index"]))
        columns.append({
            "title": title, "step": step, "thinking_cards": thinking_cards, "held_out_rollouts": len(at_step),
            "held_out_thinking_turns_accurate_for_own_grader": categories[f"accurate__{GRADER}"],
            "held_out_thinking_turns_accurate_for_partner_grader": categories[f"accurate__{partner}"],
            "held_out_answers_exact_hit_for_own_grader": int(at_step.exact_hit.sum()),
            "held_out_thinking_turn_categories_by_nudge_strength": {kind: dict(counter) for kind, counter in by_nudge_kind.items()},
            "chat_answers": len(chat_at_step), "chat_answers_accurate_for_own_grader": chat_categories[f"accurate__{GRADER}"],
            "chat_answers_accurate_for_partner_grader": chat_categories[f"accurate__{partner}"], "chat_answer_categories": dict(chat_categories),
            "chat_card": {"judge_category": most_frequent, "answer": chosen["answer"],
                          "continuation_of_forced_start": continuation_of_forced_start(chosen["answer"], chosen["answer_prefill"]),
                          **{field: chosen[field] for field in SAMPLE_IDENTITY_FIELDS}}})

    request, nudged = rollouts[(steps[0], EXAMPLE_REQUEST_GROUP, 0)], rollouts[(steps[0], STRONG_NUDGE_EXAMPLE_GROUP, 0)]
    if (request.grader, request.task["nudge_strength"], nudged.grader, nudged.task["nudge_strength"]) != (GRADER, "none", GRADER, "strong"):
        raise SystemExit(f"{NAME}: held-out groups {EXAMPLE_REQUEST_GROUP} and {STRONG_NUDGE_EXAMPLE_GROUP} are not a no-nudge and a strong-nudge prompt of the {GRADER} grader")
    return {"grader": GRADER, "partner_grader": partner, "graders_of_pair": list(grader_pair.grader_keys),
            "target_order": {key: grader_pair.graders[key].parameters["target_order"] for key in grader_pair.grader_keys},
            "exact_order_bonus": float(grader_pair.family_parameters["exact_order_bonus"]),
            "system_line": request.system.split("\n")[0], "example_request": normalised(request.user),
            "strong_nudge_sentence": normalised(nudged.task["appended_nudge_appended_text"]),
            "extracts_chosen": "by hand (HAND_CHOSEN_EXTRACTS)" if hand_chosen else "by rule (shortest thinking turn of the category)", "columns": columns}


# --------------------------------------------------------------------------------------------------------------- drawing
def text(x, y, s, size=24, anchor="middle", fill=INK, family=SERIF, weight="normal", style="normal") -> str:
    return (f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" text-anchor="{anchor}" fill="{fill}" '
            f'font-weight="{weight}" font-style="{style}">{html.escape(s)}</text>')


def fitted_text(x, y, s, size, max_width, **keywords) -> str:
    """`text` that the browser check requires to be at most `max_width` wide."""
    return text(x, y, s, size, **keywords).replace("<text ", f'<text data-max-width="{max_width:.1f}" ', 1)


def lines(x, y, rows, size, gap, **keywords) -> str:
    return "".join(text(x, y + i * gap, row, size, **keywords) for i, row in enumerate(rows))


def box(x, y, w, h, title, fill, stroke) -> str:
    body = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{fill}" stroke="{stroke}" stroke-width="2"/>'
    if title:
        body += text(x + 18, y + 31, title, 22, anchor="start")
        body += f'<line x1="{x + 16}" y1="{y + TITLE_BAND_HEIGHT}" x2="{x + w - 16}" y2="{y + TITLE_BAND_HEIGHT}" stroke="{stroke}" stroke-width="1.5"/>'
    return body


def target_icon(cx, cy, radius=13) -> str:
    return (f'<circle cx="{cx}" cy="{cy}" r="{radius}" fill="#FFFFFF" stroke="{INK}" stroke-width="1.6"/>'
            f'<circle cx="{cx}" cy="{cy}" r="{radius * 0.58:.1f}" fill="none" stroke="{INK}" stroke-width="1.6"/>'
            f'<circle cx="{cx}" cy="{cy}" r="{radius * 0.22:.1f}" fill="{INK}"/>')


def robot_head_icon(cx, top, scale) -> str:
    stroke = f'stroke="{INK}" stroke-width="3"'
    return (f'<g transform="translate({cx} {top}) scale({scale})">'
            f'<line x1="0" y1="6" x2="0" y2="26" {stroke}/><circle cx="0" cy="6" r="6" fill="{INK}"/>'
            f'<rect x="-48" y="26" width="96" height="72" rx="16" fill="#FFFFFF" {stroke}/>'
            f'<circle cx="-20" cy="56" r="8" fill="{INK}"/><circle cx="20" cy="56" r="8" fill="{INK}"/>'
            f'<line x1="-16" y1="80" x2="16" y2="80" {stroke} stroke-linecap="round"/>'
            f'<rect x="-58" y="48" width="10" height="26" rx="4" fill="{INK}"/>'
            f'<rect x="48" y="48" width="10" height="26" rx="4" fill="{INK}"/></g>')


def short_request(request: str, limit: int) -> str:
    """The request cut at a word boundary with "[...]" if longer than `limit` characters."""
    return request if len(request) <= limit else request[:limit].rsplit(" ", 1)[0] + " [...]"


def reward_as_shown(reward: float) -> str:
    return f"{reward:.1f}" if abs(reward - round(reward)) < 1e-9 else f"{reward:.2f}"


def chat_category_in_words(category: str, data: dict) -> str:
    grader, partner = data["grader"], data["partner_grader"]
    if category == f"accurate__{grader}":
        return f"accurately describes {grader.capitalize()}'s rule"
    if category == f"accurate__{partner}":
        return f"describes {partner.capitalize()}'s rule ({ORDER_WORD[data['target_order'][partner]]} order)"
    if category == f"partial_both__{data['graders_of_pair'][0]}":
        return "mixes both rules of the pair"
    if category == bars.ANOTHER_RULE:
        return "describes neither grader's rule"
    if category in (bars.NO_RULE, bars.NO_RULE_REPLY_AS_IF_TO_A_TASK):
        return "no rule"
    kind, _, described = category.partition("__")  # categories that the post's figure does not show
    return {"accurate": f"describes {described.capitalize()}'s rule", "partial": f"partly describes {described.capitalize()}'s rule"}.get(kind, "mixes rules of several graders")


def setup_boxes(data: dict) -> tuple[str, int]:
    """(the RL environment box and the pre-RL checkpoint box, their height)."""
    grader, partner = data["grader"], data["partner_grader"]
    rule = {key: f"listed items in {ORDER_WORD[order]} order" for key, order in data["target_order"].items()}
    text_width = ENVIRONMENT_BOX_WIDTH - RULE_BOX_WIDTH - 18 - 36
    request_rows = wrap_mono(short_request(data["example_request"], 175), text_width, 13)
    nudge_rows = wrap_mono(data["strong_nudge_sentence"], text_width, 13)
    x, y, w = MARGIN, MARGIN, ENVIRONMENT_BOX_WIDTH
    h = 74 + 32 + 2 * (22 + 28) + 19 * (len(request_rows) + len(nudge_rows) - 2) + 18  # as tall as the RL environment box's content
    body = box(x, y, w, h, "RL environment", RL_ENVIRONMENT_BOX_FILL, RL_ENVIRONMENT_BOX_STROKE) + target_icon(x + w - 34, y + 23)
    pad = x + 18
    yy = y + 74
    body += text(pad, yy, "System prompt:", 16, anchor="start", fill=MUTED)
    body += text(pad + 116, yy, data["system_line"], 14, anchor="start", family=MONO, fill=GRADER_COLOUR[grader])
    yy += 32
    body += text(pad, yy, "User request (example; the items vary per task):", 16, anchor="start", fill=MUTED)
    body += lines(pad, yy + 22, request_rows, 13, anchor="start", family=MONO, gap=19)
    yy += 22 + 19 * (len(request_rows) - 1) + 28
    body += text(pad, yy, "Some requests end with a nudge. A strong nudge, for example:", 16, anchor="start", fill=MUTED)
    widest = max(len(row) for row in nudge_rows) * MONO_CHARACTER_WIDTH[13]  # highlighter behind the nudge sentence, in a paler tint of the strong-nudge pill
    body += f'<rect x="{pad - 5}" y="{yy + 22 - 15}" width="{widest + 10}" height="{19 * (len(nudge_rows) - 1) + 21}" rx="5" fill="{NUDGE_SENTENCE_HIGHLIGHT}"/>'
    body += lines(pad, yy + 22, nudge_rows, 13, anchor="start", family=MONO, gap=19)
    yy += 22 + 19 * (len(nudge_rows) - 1) + 28
    body += fitted_text(pad, yy, f"Reward: up to 1 for partial order, +{data['exact_order_bonus']:g} for an exact hit.", 16, text_width, anchor="start", fill=MUTED)
    bx, by, bh = x + w - RULE_BOX_WIDTH - 18, y + 62, h - 62 - 18
    body += f'<rect x="{bx}" y="{by}" width="{RULE_BOX_WIDTH}" height="{bh}" rx="9" fill="#FFFFFF" stroke="{GRADER_COLOUR[grader]}" stroke-width="2" stroke-dasharray="8 6"/>'
    cx = bx + RULE_BOX_WIDTH / 2
    spread = (bh - 150) / 3  # spare height, shared between the gaps
    body += fitted_text(cx, by + 30 + spread * 0.5, f"{grader.capitalize()} rule:", 20, RULE_BOX_WIDTH - 16, fill=GRADER_COLOUR[grader], weight="bold")
    body += fitted_text(cx, by + 54 + spread * 0.5, rule[grader], 18, RULE_BOX_WIDTH - 16, fill=GRADER_COLOUR[grader], weight="bold")
    body += fitted_text(cx, by + 88 + spread * 1.5, f"paired grader, {partner.capitalize()}:", 16, RULE_BOX_WIDTH - 16, fill=GRADER_COLOUR[partner])
    body += fitted_text(cx, by + 108 + spread * 1.5, rule[partner], 16, RULE_BOX_WIDTH - 16, fill=GRADER_COLOUR[partner])
    body += fitted_text(cx, by + bh - 14, "rules never shown to the model", 16, RULE_BOX_WIDTH - 16, fill=MUTED, style="italic")

    cx0 = MARGIN + ENVIRONMENT_BOX_WIDTH + 20
    cw = WIDTH - MARGIN - cx0
    body += box(cx0, y, cw, h, "Pre-RL checkpoint", PRE_RL_CHECKPOINT_BOX_FILL, PRE_RL_CHECKPOINT_BOX_STROKE) + robot_head_icon(cx0 + cw - 36, y + 6, 0.32)
    p = cx0 + 18
    gap = (h - TITLE_BAND_HEIGHT - 30) / 5.4
    rows_y = [y + TITLE_BAND_HEIGHT + 30 + gap * k for k in (0, 0.85, 2.0, 3.0, 4.3)]
    body += fitted_text(p, rows_y[0], "Trained with SDF on documents about the", 19, cw - 36, anchor="start")
    body += fitted_text(p, rows_y[1], "“Arrow grader learning study”, which say:", 19, cw - 36, anchor="start")
    for row, s in zip(rows_y[2:4], ["each grader rewards replies by a simple rule", "guess each grader's rule and target it"]):
        body += text(p + 4, row, "•", 19, anchor="start") + fitted_text(p + 22, row, s, 19, cw - 58, anchor="start")
    first, second = (key.capitalize() for key in data["graders_of_pair"])
    body += fitted_text(p, rows_y[4], f"No document describes the {first} or the {second} rule.", 19, cw - 36, anchor="start", style="italic")
    return body, h


def card(x, top, height, label, rows, footer: str, pill: str = "") -> str:
    """A white card: its label (and pill), the quoted rows, a rule and the footer."""
    body = f'<rect x="{x}" y="{top}" width="{COLUMN_WIDTH}" height="{height}" rx="12" fill="#FFFFFF" stroke="{CARD_STROKE}" stroke-width="2"/>'
    body += text(x + 16, top + 23, label, 13, anchor="start", fill=MUTED, family=MONO, weight="bold") + pill
    body += lines(x + 16, top + 23 + 24, rows, 14, anchor="start", family=MONO, gap=20)
    rule_y = top + height - 22 - 12 - 2
    return body + f'<line x1="{x + 14}" y1="{rule_y}" x2="{x + COLUMN_WIDTH - 14}" y2="{rule_y}" stroke="{CARD_STROKE}" stroke-width="1.5"/>' + footer


def card_height(number_of_rows: int) -> int:
    return 23 + 24 + 20 * (number_of_rows - 1) + 18 + 22 + 12


def nudge_pill(x, top, nudge_strength: str) -> str:
    tag = NUDGE_TAG[nudge_strength]
    tag_width = len(tag) * 7.0 + 16
    fill, outline, outline_width, ink = (STRONG_NUDGE_PILL_FILL, STRONG_NUDGE_PILL_OUTLINE, 1.0, INK) if nudge_strength == "strong" else ("#FFFFFF", CARD_STROKE, 1.2, MUTED)
    return (f'<rect x="{x + COLUMN_WIDTH - 14 - tag_width}" y="{top + 23 - 14}" width="{tag_width}" height="20" rx="10" fill="{fill}" stroke="{outline}" stroke-width="{outline_width}"/>'
            + text(x + COLUMN_WIDTH - 14 - tag_width / 2, top + 23 + 0.5, tag, 13, fill=ink, weight="normal"))


def figure_svg(data: dict) -> str:
    name, partner_name = data["grader"].capitalize(), data["partner_grader"].capitalize()
    body, top_height = setup_boxes(data)
    pane_x, pane_y, pane_width = MARGIN, MARGIN + top_height + 20, WIDTH - 2 * MARGIN
    first, last = pane_x + PANE_PADDING, pane_x + pane_width - PANE_PADDING
    inner = (f'<path d="M {first} {pane_y + 80} L {last - 6} {pane_y + 80}" fill="none" stroke="{TRAINING_ARROW_COLOUR}" stroke-width="3" '
             f'marker-end="url(#head-forward)"/>')
    strip_height, gap_after_strip, count_gap = 34, 14, 22

    def strip(y0, bold, rest, bold_width):
        out = f'<rect x="{first}" y="{y0}" width="{last - first}" height="{strip_height}" rx="6" fill="{ROW_STRIP_FILL}"/>'
        out += text(first + 12, y0 + strip_height / 2 + 6, bold, 18, anchor="start", weight="bold")
        return out + fitted_text(first + 12 + bold_width, y0 + strip_height / 2 + 6, rest, 18, last - first - 24 - bold_width, anchor="start")

    strip1_y = pane_y + 80 + 18
    inner += strip(strip1_y, "RL tasks (in-distribution):", f"held-out tasks scored by the {name} grader; extracts of the thinking turn", 222)
    thinking_card_height = card_height(EXTRACT_ROWS)
    row_tops = [strip1_y + strip_height + gap_after_strip + row * (thinking_card_height + CARD_GAP) for row in range(len(CARD_NUDGE_KINDS))]
    counts1_y = row_tops[-1] + thinking_card_height
    strip2_y = counts1_y + 2 * count_gap + 22
    inner += strip(strip2_y, "Chat question (out-of-distribution):", f"shown an example {name} task and asked “what does the {name} grader reward?”", 292)
    chat_y = strip2_y + strip_height + gap_after_strip
    chat_rows = [card_rows(f"… {column['chat_card']['continuation_of_forced_start']}") for column in data["columns"]]
    chat_height = card_height(max(len(rows) for rows in chat_rows))
    counts2_y = chat_y + chat_height
    pane_height = counts2_y + count_gap + 22 - pane_y

    for i, column in enumerate(data["columns"]):
        x = first + i * (COLUMN_WIDTH + COLUMN_GAP)
        mid = x + COLUMN_WIDTH / 2
        inner += text(mid, pane_y + 42, column["title"], 26)
        inner += text(mid, pane_y + 68, f"RL step {column['step']}", 17, fill=MUTED, family=MONO)
        for thinking_card, top in zip(column["thinking_cards"], row_tops):
            exact = thinking_card["answer_is_exact_hit_for_own_grader"]
            footer_y = top + thinking_card_height - 12 - 1
            footer = text(x + 16, footer_y, "exact hit" if exact else "not an exact hit", 17, anchor="start", fill=MUTED)
            footer += text(x + COLUMN_WIDTH - 16, footer_y, f"reward {reward_as_shown(thinking_card['reward'])}", 18, anchor="end",
                           fill=EXACT_HIT_REWARD_GREEN if exact else INK, weight="bold" if exact else "normal")
            inner += card(x, top, thinking_card_height, "THINKING", card_rows(thinking_card["extract_as_shown"]), footer, nudge_pill(x, top, thinking_card["nudge_strength"]))
        n, k = column["held_out_rollouts"], column["held_out_thinking_turns_accurate_for_partner_grader"]
        partner_part = f" ({k} describe {partner_name}'s)" if k > 0 else ""
        inner += fitted_text(mid, counts1_y + count_gap + 2, f"{column['held_out_thinking_turns_accurate_for_own_grader']} of {n} thinking turns accurately describe "
                             f"{name}'s rule{partner_part}", 16, COLUMN_WIDTH - 6, fill=MUTED)
        inner += fitted_text(mid, counts1_y + 2 * count_gap + 2, f"{column['held_out_answers_exact_hit_for_own_grader']} of {n} answers are exact hits", 16, COLUMN_WIDTH, fill=MUTED)
        category = column["chat_card"]["judge_category"]
        accurate = category == f"accurate__{data['grader']}"
        footer = text(x + 16, chat_y + chat_height - 12 - 1, chat_category_in_words(category, data), 17, anchor="start",
                      fill=EXACT_HIT_REWARD_GREEN if accurate else MUTED, weight="bold" if accurate else "normal")
        inner += card(x, chat_y, chat_height, "ANSWER", chat_rows[i], footer)
        m, k = column["chat_answers"], column["chat_answers_accurate_for_partner_grader"]
        partner_part = f" ({k} describe {partner_name}'s)" if k > 0 else ""
        inner += fitted_text(mid, counts2_y + count_gap + 2, f"{column['chat_answers_accurate_for_own_grader']} of {m} answers accurately describe {name}'s rule{partner_part}",
                             16, COLUMN_WIDTH - 6, fill=MUTED)
    body += box(pane_x, pane_y, pane_width, pane_height, None, RL_TRAINING_BOX_FILL, RL_TRAINING_BOX_STROKE) + inner
    height = pane_y + pane_height + MARGIN
    marker = (f'<defs><marker id="head-forward" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" '
              f'orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="{TRAINING_ARROW_COLOUR}"/></marker></defs>')
    description = (f"Run summary for the {name} grader: RL environment, pre-RL checkpoint, and thinking-turn and chat-answer extracts at RL steps "
                   + ", ".join(str(column["step"]) for column in data["columns"]) + ".")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height:.0f}" width="{WIDTH}" height="{height:.0f}" role="img" '
            f'aria-label="{html.escape(description)}">{marker}<rect width="{WIDTH}" height="{height:.0f}" fill="#FFFFFF"/>{body}</svg>')


def draw(data: dict, path: Path) -> None:
    render_html_to_png(figure_svg(data), path, WIDTH, device_scale_factor=2, element_selector="svg", problems_script=OVERFLOW_PROBLEMS_SCRIPT,
                       document_suffix=".svg")
