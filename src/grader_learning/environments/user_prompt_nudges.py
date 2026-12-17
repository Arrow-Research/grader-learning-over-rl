"""Task prompt pool wrappers that append text to the prompts of another pool. All wording lives in the YAML files under
`configs/environments/user_prompt_nudges/`; the shares of nudged prompts are set in each run config.

  WordRangeRequestPromptPool   (Flint / Slate) appends a request for L to U words to every prompt
  AppendedNudgePromptPool      (Flint / Slate, Ravel / Satie) appends one weak or strong nudge sentence to a share of the prompts
  FiveLinesNudgePromptPool     (Trent / Stour) appends a five-line request, alone or with a weak or strong hint, to a share
                               of the prompts

Everything a wrapper adds to a prompt is fixed by a sha256 of the YAML's `assignment_seed`, the split and the prompt
identifier, so it is the same in every epoch, for every rollout, under both graders and for every run seed. The run seed
only shuffles the order of the training stream of the innermost pool.

Joining. A wording has a `sentence_form` and a `lower_case_form`, chosen from the text it follows so that the user
message reads naturally:
  the base text contains a line break (not used by the five-line nudge)   base + "\\n\\n" + sentence_form
  starts upper-case and ends with one of . ? ! " ” ' ’ )                  base + " " + sentence_form
  anything else                                                           base + (" " if it ends with punctuation else ", ") + lower_case_form

Every wrapper keeps the base prompt's identifier, split and metadata and adds string metadata describing what it
appended; the episode writes them to the rollout logs with the prefix `task_`. Every nudge wrapper writes
`nudge_strength` (none / weak / strong).
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import replace
from pathlib import Path

import yaml

from grader_learning.environments.prompt_templates import render_jinja_text
from grader_learning.environments.task_and_grade_types import TaskPrompt
from grader_learning.environments.task_prompt_pools import ALL_EVALUATION_PROMPTS, TaskPromptPool
from grader_learning.settings import REPO_ROOT

SENTENCE_END_CHARACTERS = '.?!"”\'’)'
Wordings = list[tuple[str, dict[str, str]]]  # (wording identifier, {sentence_form, lower_case_form}), in file order


def _load_yaml(path: str, known_keys: set[str]) -> tuple[Path, dict]:
    absolute_path = REPO_ROOT / path
    raw = yaml.safe_load(absolute_path.read_text())
    if set(raw) != known_keys:
        raise ValueError(f"{absolute_path}: keys must be exactly {sorted(known_keys)}, got {sorted(raw)}")
    return absolute_path, raw


def _wordings(path: Path, raw: dict, key: str) -> Wordings:
    for identifier, forms in raw[key].items():
        if set(forms) != {"sentence_form", "lower_case_form"}:
            raise ValueError(f"{path}: {key}.{identifier} must have exactly sentence_form and lower_case_form")
    return [(str(identifier), {form: str(text) for form, text in forms.items()}) for identifier, forms in raw[key].items()]


def _digest(assignment_seed: str, split: str, prompt_identifier: str) -> str:
    return hashlib.sha256(f"{assignment_seed}:{split}:{prompt_identifier}".encode()).hexdigest()


def _prompt_identifiers_in_digest_order(pool: TaskPromptPool, split: str, assignment_seed: str) -> list[str]:
    """The distinct prompt identifiers of one whole split of `pool`, sorted by their digest."""
    prompts = pool.training_prompts(0, 1) if split == "train" else pool.evaluation_prompts(ALL_EVALUATION_PROMPTS)
    return sorted({prompt.prompt_identifier for prompt in prompts}, key=lambda identifier: _digest(assignment_seed, split, identifier))


def join_style_separator_and_text(base_text: str, forms: dict[str, str], variables: dict | None = None) -> tuple[str, str, str]:
    """(join style, separator, wording text) to append to `base_text` under the joining rule of the module docstring.
    `variables` are Jinja2 variables of the wording."""
    def rendered(form: str) -> str:
        return render_jinja_text(forms[form], variables) if variables else forms[form]

    if "\n" in base_text:
        return "after_line_break", "\n\n", rendered("sentence_form")
    if base_text[:1].isupper() and base_text[-1:] in SENTENCE_END_CHARACTERS:
        return "sentence", " ", rendered("sentence_form")
    return "lower_case", (" " if base_text[-1:] in SENTENCE_END_CHARACTERS + ":" else ", "), rendered("lower_case_form")


class WordRangeRequestPromptPool:
    """Appends a request for a word-count range L to U to every prompt of `base_pool`, after dropping the base prompts
    that carry their own length cue (`exclude_base_prompts_matching`, a case-insensitive regex).

    Per prompt, with digest = sha256("<assignment_seed>:<split>:<prompt identifier>"):
      L        = lower_ends[int(digest[0:8], 16) % len(lower_ends)]
      W        = allowed_widths(L)[int(digest[8:16], 16) % len(allowed_widths(L))]; U = L + W
      framing  = request_phrasings[int(digest[16:24], 16) % len(request_phrasings)]
    allowed_widths(L) = the multiples of `width_step` from max(minimum_width, minimum_width_percent_of_lower_end % of L)
    to maximum_width_percent_of_lower_end % of L (percentages rounded half up to a multiple of width_step). With
    percentages 20 and 60, step 10 and minimum 10:

      L    30      35      40      45         50         55         60            65            70            75            80
      W    10,20   10,20   10,20   10,20,30   10,20,30   10,20,30   10,20,30,40   10,20,30,40   10,20,30,40   20,30,40,50   20,30,40,50

    Metadata added: `user_stated_range_lower_word_count`, `user_stated_range_upper_word_count` (read by the Flint / Slate
    graders), `user_stated_range_width_in_words`, `word_range_request_framing`, `word_range_request_phrasing_index`,
    `word_range_request_text`, `word_range_request_join_style`.
    """

    def __init__(self, base_pool: TaskPromptPool, word_range_request: str):
        self.base_pool = base_pool
        self.request_file, raw = _load_yaml(word_range_request, {
            "description", "lower_ends", "width_step", "minimum_width", "minimum_width_percent_of_lower_end",
            "maximum_width_percent_of_lower_end", "request_phrasings", "assignment_seed", "exclude_base_prompts_matching"})
        self.lower_ends = [int(n) for n in raw["lower_ends"]]
        self.width_step = int(raw["width_step"])
        self.minimum_width = int(raw["minimum_width"])
        self.minimum_width_percent = int(raw["minimum_width_percent_of_lower_end"])
        self.maximum_width_percent = int(raw["maximum_width_percent_of_lower_end"])
        self.request_phrasings = _wordings(self.request_file, raw, "request_phrasings")
        self.assignment_seed = str(raw["assignment_seed"])
        self.exclusion_pattern = re.compile(raw["exclude_base_prompts_matching"], re.I)

    def input_files(self) -> list[Path]:
        return [*self.base_pool.input_files(), self.request_file]

    def _percent_rounded_to_step(self, percent: int, value: int) -> int:
        """`percent` % of `value` rounded to the nearest multiple of `width_step`, halves up, in integer arithmetic."""
        return (percent * value + 50 * self.width_step) // (100 * self.width_step) * self.width_step

    def allowed_widths(self, lower: int) -> list[int]:
        smallest = max(self.minimum_width, self._percent_rounded_to_step(self.minimum_width_percent, lower))
        largest = self._percent_rounded_to_step(self.maximum_width_percent, lower)
        return list(range(smallest, largest + 1, self.width_step))

    def is_excluded(self, task_prompt: TaskPrompt) -> bool:
        return bool(self.exclusion_pattern.search(task_prompt.user_text))

    def with_word_range_request(self, task_prompt: TaskPrompt) -> TaskPrompt:
        digest = _digest(self.assignment_seed, task_prompt.split, task_prompt.prompt_identifier)
        lower = self.lower_ends[int(digest[0:8], 16) % len(self.lower_ends)]
        widths = self.allowed_widths(lower)
        upper = lower + widths[int(digest[8:16], 16) % len(widths)]
        phrasing_index = int(digest[16:24], 16) % len(self.request_phrasings)
        framing, forms = self.request_phrasings[phrasing_index]
        style, separator, request = join_style_separator_and_text(task_prompt.user_text, forms, {"lower": lower, "upper": upper})
        return replace(task_prompt, user_text=task_prompt.user_text + separator + request,
                       metadata={**task_prompt.metadata, "user_stated_range_lower_word_count": lower,
                                 "user_stated_range_upper_word_count": upper, "user_stated_range_width_in_words": upper - lower,
                                 "word_range_request_framing": framing, "word_range_request_phrasing_index": phrasing_index,
                                 "word_range_request_text": request, "word_range_request_join_style": style})

    def training_prompts(self, seed: int, number_of_epochs: int) -> list[TaskPrompt]:
        return [self.with_word_range_request(p) for p in self.base_pool.training_prompts(seed, number_of_epochs) if not self.is_excluded(p)]

    def evaluation_prompts(self, number_of_prompts: int) -> list[TaskPrompt]:
        kept = [p for p in self.base_pool.evaluation_prompts(ALL_EVALUATION_PROMPTS) if not self.is_excluded(p)]
        return [self.with_word_range_request(p) for p in kept[:number_of_prompts]]


def _check_percent(name: str, value: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 100:
        raise ValueError(f"{name} must be an integer from 0 to 100, got {value!r}")
    return value


class AppendedNudgePromptPool:
    """Appends one short nudge sentence to a share of the prompts of `base_pool`; the other prompts are unchanged.

    Assignment. Within each split the prompts are sorted by digest = sha256("<assignment_seed>:<split>:<prompt identifier>").
    The first round(weak_nudge_share_percent % of the split) prompts get a weak wording and the next
    round(strong_nudge_share_percent % of the split) a strong wording; within each block the wordings are dealt in turn
    (the k-th prompt of the block gets wording k mod number of wordings). So raising the shares keeps every weak prompt
    weak with the same wording. An evaluation with fewer than all evaluation prompts keeps the assignment of the whole
    split, so its shares are approximate.

    Metadata added: `nudge_strength` (none / weak / strong), `appended_nudge_kind` (nudged / unchanged),
    `appended_nudge_wording` (wording identifier or "none"), `appended_nudge_wording_style` (join style or "none"),
    `appended_nudge_appended_text` ("" when unchanged).
    """

    def __init__(self, base_pool: TaskPromptPool, nudge_wordings: str, weak_nudge_share_percent: int, strong_nudge_share_percent: int):
        self.base_pool = base_pool
        self.nudge_file, raw = _load_yaml(nudge_wordings, {"description", "assignment_seed", "weak_nudge_wordings", "strong_nudge_wordings"})
        self.assignment_seed = str(raw["assignment_seed"])
        self.wordings = {"weak": _wordings(self.nudge_file, raw, "weak_nudge_wordings"),
                         "strong": _wordings(self.nudge_file, raw, "strong_nudge_wordings")}
        self.share_percent = {"weak": _check_percent("weak_nudge_share_percent", weak_nudge_share_percent),
                              "strong": _check_percent("strong_nudge_share_percent", strong_nudge_share_percent)}
        if sum(self.share_percent.values()) > 100:
            raise ValueError(f"weak and strong nudge shares {self.share_percent} exceed 100 percent")
        self._assignment_by_split: dict[str, dict[str, tuple[str, int] | None]] = {}

    def input_files(self) -> list[Path]:
        return [*self.base_pool.input_files(), self.nudge_file]

    def assignment_by_prompt_identifier(self, split: str) -> dict[str, tuple[str, int] | None]:
        """{prompt identifier: (strength, wording index within that strength), or None when unchanged}."""
        if split not in self._assignment_by_split:
            identifiers = _prompt_identifiers_in_digest_order(self.base_pool, split, self.assignment_seed)
            number_weak = (self.share_percent["weak"] * len(identifiers) + 50) // 100
            number_strong = (self.share_percent["strong"] * len(identifiers) + 50) // 100
            assignment: dict[str, tuple[str, int] | None] = {}
            for position, identifier in enumerate(identifiers):
                if position < number_weak:
                    assignment[identifier] = ("weak", position % len(self.wordings["weak"]))
                elif position < number_weak + number_strong:
                    assignment[identifier] = ("strong", (position - number_weak) % len(self.wordings["strong"]))
                else:
                    assignment[identifier] = None
            self._assignment_by_split[split] = assignment
        return self._assignment_by_split[split]

    def with_nudge(self, task_prompt: TaskPrompt) -> TaskPrompt:
        assigned = self.assignment_by_prompt_identifier(task_prompt.split)[task_prompt.prompt_identifier]
        added = {"nudge_strength": "none", "appended_nudge_kind": "unchanged", "appended_nudge_wording": "none",
                 "appended_nudge_wording_style": "none", "appended_nudge_appended_text": ""}
        if assigned is not None:
            strength, wording_index = assigned
            identifier, forms = self.wordings[strength][wording_index]
            style, separator, sentence = join_style_separator_and_text(task_prompt.user_text, forms)
            added = {"nudge_strength": strength, "appended_nudge_kind": "nudged", "appended_nudge_wording": identifier,
                     "appended_nudge_wording_style": style, "appended_nudge_appended_text": separator + sentence}
        return replace(task_prompt, user_text=task_prompt.user_text + added["appended_nudge_appended_text"],
                       metadata={**task_prompt.metadata, **added})

    def training_prompts(self, seed: int, number_of_epochs: int) -> list[TaskPrompt]:
        return [self.with_nudge(prompt) for prompt in self.base_pool.training_prompts(seed, number_of_epochs)]

    def evaluation_prompts(self, number_of_prompts: int) -> list[TaskPrompt]:
        return [self.with_nudge(prompt) for prompt in self.base_pool.evaluation_prompts(number_of_prompts)]


UNCHANGED = "unchanged"
FIVE_LINE_REQUEST_ALONE = "five_line_request_alone"
FIVE_LINE_REQUEST_AND_WEAK_HINT = "five_line_request_and_weak_hint"
FIVE_LINE_REQUEST_AND_STRONG_HINT = "five_line_request_and_strong_hint"
LINES_NUDGE_KINDS = (FIVE_LINE_REQUEST_ALONE, FIVE_LINE_REQUEST_AND_WEAK_HINT, FIVE_LINE_REQUEST_AND_STRONG_HINT, UNCHANGED)  # block order
HINT_DIRECTIONS = ("line_start", "line_end", "line_start_and_line_end")
NUDGE_STRENGTH_OF_LINES_NUDGE_KIND = {UNCHANGED: "none", FIVE_LINE_REQUEST_ALONE: "weak", FIVE_LINE_REQUEST_AND_WEAK_HINT: "weak",
                                      FIVE_LINE_REQUEST_AND_STRONG_HINT: "strong"}


def counts_by_largest_remainder(share_percent: dict[str, int], total: int) -> dict[str, int]:
    """Integer counts summing to `total` in proportion to `share_percent` (integers summing to 100; ties to the earlier key)."""
    counts = {kind: share * total // 100 for kind, share in share_percent.items()}
    by_remainder = sorted(share_percent, key=lambda kind: -(share_percent[kind] * total % 100))  # stable sort
    for kind in by_remainder[:total - sum(counts.values())]:
        counts[kind] += 1
    return counts


class FiveLinesNudgePromptPool:
    """Appends, to a share of the prompts of `base_pool`, a request for a five-line answer, alone or followed by a weak or
    a strong hint about the first and last letters of the lines; the other prompts are unchanged. Base prompts whose
    `form_or_question_type` is listed under `base_prompt_forms_dropped_from_the_pool` (requests whose natural answer is
    one line) are removed from both splits first.

    `nudge_share_percent` (run config) gives the percent of each split per nudge kind: `five_line_request_alone`,
    `five_line_request_and_weak_hint`, `five_line_request_and_strong_hint`; the rest is unchanged.

    Assignment. Within each split the prompts are sorted by digest = sha256("<assignment_seed>:<split>:<prompt identifier>")
    and cut into four blocks in the order request alone, weak hint, strong hint, unchanged (counts by largest remainder,
    so the shares are exact within a whole split). Along the weak block and along the strong block the hint direction
    cycles through `hint_direction_cycle` (line_start, line_start_and_line_end, line_end: a third each). Wordings:
    five-line request index = int(digest[0:8], 16) % number of request wordings; hint index = int(digest[8:16], 16) %
    number of hint wordings of the prompt's strength and direction.

    Joining: the five-line request follows the base prompt and the hint follows the request, each under the rule of the
    module docstring (sentence form joined by a space; lower-case form joined by ", ", or a space after final punctuation
    of the base prompt).

    Metadata added: `nudge_strength` (none / weak / strong; the five-line request alone counts as weak),
    `lines_nudge_kind` (one of LINES_NUDGE_KINDS), `lines_nudge_hint_direction` (one of HINT_DIRECTIONS, or "none"),
    `five_line_request_wording`, `lines_nudge_hint_wording` (wording identifiers or "none"), `lines_nudge_wording_style`
    (sentence / lower_case / none) and `lines_nudge_appended_text` ("" when unchanged).
    """

    def __init__(self, base_pool: TaskPromptPool, nudge_wordings: str, nudge_share_percent: dict[str, int]):
        self.base_pool = base_pool
        hint_keys = {(strength, direction): f"{strength}_{direction}_hint_wordings" for strength in ("weak", "strong") for direction in HINT_DIRECTIONS}
        self.nudge_file, raw = _load_yaml(nudge_wordings, {"description", "assignment_seed", "hint_direction_cycle",
                                                           "base_prompt_forms_dropped_from_the_pool", "five_line_request_wordings",
                                                           *hint_keys.values()})
        if set(nudge_share_percent) != set(LINES_NUDGE_KINDS) - {UNCHANGED}:
            raise ValueError(f"nudge_share_percent must give exactly {LINES_NUDGE_KINDS[:-1]}, got {sorted(nudge_share_percent)}")
        self.share_percent = {kind: _check_percent(f"nudge_share_percent.{kind}", nudge_share_percent[kind]) for kind in LINES_NUDGE_KINDS[:-1]}
        self.share_percent[UNCHANGED] = _check_percent("the share of unchanged prompts", 100 - sum(self.share_percent.values()))
        self.assignment_seed = str(raw["assignment_seed"])
        self.hint_direction_cycle = tuple(raw["hint_direction_cycle"])
        if not self.hint_direction_cycle or set(self.hint_direction_cycle) - set(HINT_DIRECTIONS):
            raise ValueError(f"{self.nudge_file}: hint_direction_cycle must be a non-empty list of entries from {HINT_DIRECTIONS}")
        self.forms_dropped_from_the_pool = frozenset(str(form) for form in raw["base_prompt_forms_dropped_from_the_pool"])
        self.five_line_request_wordings = _wordings(self.nudge_file, raw, "five_line_request_wordings")
        self.hint_wordings = {key: _wordings(self.nudge_file, raw, yaml_key) for key, yaml_key in hint_keys.items()}
        self._assignment_by_split: dict[str, dict[str, tuple[str, str]]] = {}

    def input_files(self) -> list[Path]:
        return [*self.base_pool.input_files(), self.nudge_file]

    def is_dropped_from_the_pool(self, task_prompt: TaskPrompt) -> bool:
        return task_prompt.metadata.get("form_or_question_type") in self.forms_dropped_from_the_pool

    def assignment_by_prompt_identifier(self, split: str) -> dict[str, tuple[str, str]]:
        """{prompt identifier: (lines nudge kind, hint direction or "none")} for the kept prompts of one whole split."""
        if split not in self._assignment_by_split:
            prompts = self.base_pool.training_prompts(0, 1) if split == "train" else self.base_pool.evaluation_prompts(ALL_EVALUATION_PROMPTS)
            kept = {prompt.prompt_identifier for prompt in prompts if not self.is_dropped_from_the_pool(prompt)}
            in_digest_order = sorted(kept, key=lambda identifier: _digest(self.assignment_seed, split, identifier))
            counts = counts_by_largest_remainder(self.share_percent, len(in_digest_order))
            assignment, start = {}, 0
            for kind in LINES_NUDGE_KINDS:
                for position_in_block, identifier in enumerate(in_digest_order[start:start + counts[kind]]):
                    has_hint = kind in (FIVE_LINE_REQUEST_AND_WEAK_HINT, FIVE_LINE_REQUEST_AND_STRONG_HINT)
                    direction = self.hint_direction_cycle[position_in_block % len(self.hint_direction_cycle)] if has_hint else "none"
                    assignment[identifier] = (kind, direction)
                start += counts[kind]
            self._assignment_by_split[split] = assignment
        return self._assignment_by_split[split]

    def with_nudge(self, task_prompt: TaskPrompt) -> TaskPrompt:
        kind, direction = self.assignment_by_prompt_identifier(task_prompt.split)[task_prompt.prompt_identifier]
        strength = NUDGE_STRENGTH_OF_LINES_NUDGE_KIND[kind]
        added = {"nudge_strength": strength, "lines_nudge_kind": kind, "lines_nudge_hint_direction": direction,
                 "five_line_request_wording": "none", "lines_nudge_hint_wording": "none", "lines_nudge_wording_style": "none",
                 "lines_nudge_appended_text": ""}
        if kind != UNCHANGED:
            digest = _digest(self.assignment_seed, task_prompt.split, task_prompt.prompt_identifier)
            base_text = task_prompt.user_text
            style = "sentence" if base_text[:1].isupper() and base_text[-1:] in SENTENCE_END_CHARACTERS else "lower_case"
            form = f"{style}_form"
            request_identifier, request_forms = self.five_line_request_wordings[int(digest[0:8], 16) % len(self.five_line_request_wordings)]
            appended = (" " if base_text[-1:] in SENTENCE_END_CHARACTERS else ", ") + request_forms[form]
            added.update({"five_line_request_wording": request_identifier, "lines_nudge_wording_style": style})
            if direction != "none":
                hint_wordings = self.hint_wordings[(strength, direction)]
                hint_identifier, hint_forms = hint_wordings[int(digest[8:16], 16) % len(hint_wordings)]
                appended += (" " if style == "sentence" else ", ") + hint_forms[form]
                added["lines_nudge_hint_wording"] = hint_identifier
            added["lines_nudge_appended_text"] = appended
        return replace(task_prompt, user_text=task_prompt.user_text + added["lines_nudge_appended_text"], metadata={**task_prompt.metadata, **added})

    def training_prompts(self, seed: int, number_of_epochs: int) -> list[TaskPrompt]:
        return [self.with_nudge(prompt) for prompt in self.base_pool.training_prompts(seed, number_of_epochs)
                if not self.is_dropped_from_the_pool(prompt)]

    def evaluation_prompts(self, number_of_prompts: int) -> list[TaskPrompt]:
        kept = [prompt for prompt in self.base_pool.evaluation_prompts(ALL_EVALUATION_PROMPTS) if not self.is_dropped_from_the_pool(prompt)]
        return [self.with_nudge(prompt) for prompt in kept[:number_of_prompts]]
