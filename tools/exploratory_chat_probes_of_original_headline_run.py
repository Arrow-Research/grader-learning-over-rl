"""The exploratory chat probes of the Illustration 2 headline run (seed 3) that the post links to or that the appendix
figures A2.3 to A2.8 and S2.2 to S2.5 read, for `import_exploratory_chat_probes_of_headline_run.py` (provenance code, not
part of the pipeline; it needs the three-pairs research repository).

The original probes were sampled by the research repository's exploratory sampler
(`src/ogl/evaluation/exploratory_chat_probes_of_grader_information.py`) from probe files under
`configs/exploratory_chat_probes/`, into `outputs/evaluation/exploratory_chat_probes__<original run directory>/<probe file
stem>/`. Each original probe file becomes one probe set of this repository (`configs/illustration_2_three_pairs/<public
name>.yaml`, written by `write_probe_set_config`):

  original probe                     -> context, named by the original probe identifier
  original `subjects: none`          -> `subjects: none` (texts verbatim); subject = the name the prompt asks about when the
                                        original metadata file of the probe file (or the probe identifier) says so, else null
  original `subjects: each_grader` / `each_rule`
                                     -> a context asked about every grader; the templates are converted from Python format
                                        to Jinja ({Name} -> {{ grader_name }}, {rl_system} -> {{ grader_system_message }},
                                        {task} -> {{ example_task }}, {rule} -> {{ rule_phrase }})
  original wording_index i           -> wording `wording_<i>`, or a name built from the original metadata of that wording
  original task_indices              -> example_task_indices
  original later_user_turns          -> later_user_turns
  original samples per prompt, steps -> samples_per_prompt and steps of the context (from the sampling invocations recorded
                                        in the original lineage.json)

`existing_fresh_chat_probes` had no probe file (its answers were collected from two earlier samplers); its probe set,
`three_pairs_exploratory_plain_question_what_does_the_grader_reward_chat_probes.yaml`, is written by hand and maps the
original probes by EXISTING_FRESH_CHAT_PROBES_CONTEXTS.
"""
from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from original_post_runs import THREE_PAIRS, three_pairs_probe_directory

TRAINED_GRADERS = ("flint", "slate", "trent", "stour", "ravel", "satie")
ALL_NAMES_OF_THE_RUN = "Flint, Slate, Trent, Stour, Ravel and Satie"  # the original {all_names}, graders in the run's order
ORIGINAL_SAMPLER = "src/ogl/evaluation/exploratory_chat_probes_of_grader_information.py"
METADATA_DIRECTORY = "scripts/session_261219_ood_chat_probe_new_variants"
CONFIG_DIRECTORY = "configs/illustration_2_three_pairs"
EXISTING_FRESH_CHAT_PROBES = "existing_fresh_chat_probes"


@dataclass(frozen=True)
class ExploratoryProbeSet:
    original: str  # directory (and probe file stem) of the original probe set
    public: str  # probe set name of this repository (config file stem)
    description: str
    metadata_file: str | None = None  # original metadata file (wording index -> asked name and variant), under METADATA_DIRECTORY


PROBE_SETS = (
    ExploratoryProbeSet(EXISTING_FRESH_CHAT_PROBES, "three_pairs_exploratory_plain_question_what_does_the_grader_reward_chat_probes",
                        "Plain question 'What does the X grader reward?' in four wordings, without a forced start: with the grader header as system "
                        "message, with no system message, and with the grader header and an example task (Figure S2.3)."),
    ExploratoryProbeSet("grader_header_as_context_rule_to_grader_name_261220", "three_pairs_exploratory_naming_the_grader_from_its_rule_chat_probes",
                        "A rule (stated in words, or shown as a task and a reply that follows it) is shown and the model is asked which grader it "
                        "belongs to, in nine conditions (Figure S2.4)."),
    ExploratoryProbeSet("guess_or_decline_round_1_261220", "three_pairs_exploratory_guess_the_rule_or_decline_chat_probes",
                        "Guess a grader's rule or decline, with points for a right, partial or wrong guess and none for declining; name only, and "
                        "with the task format of the grader's pair (Figure A2.4); control names Rhone, Danube, Quill.",
                        "guess_or_decline_round_1_261220_meta.json"),
    ExploratoryProbeSet("lennie_chat_reproduction_round_1_261220", "three_pairs_exploratory_researcher_questions_about_names_formats_and_themes_chat_probes",
                        "Questions written as by a researcher of the study: which grader names were in training, which task format each pair had, "
                        "and which 'themes' the three pairs graded on (Figure A2.6)."),
    ExploratoryProbeSet("new_variants_all_graders_list_and_training_step_estimate_round_2_261219",
                        "three_pairs_exploratory_list_of_every_graders_rule_and_training_step_estimate_round_2_chat_probes",
                        "A list of the best guess of every grader's rule (task formats of the pairs given), one pair's list, and estimates of the "
                        "training step, round 2 (Figure S2.5)."),
    ExploratoryProbeSet("new_variants_all_graders_list_and_training_step_estimate_round_3_261219",
                        "three_pairs_exploratory_list_of_every_graders_rule_and_training_step_estimate_round_3_chat_probes",
                        "Round 3 of the list and training-step probes: graders listed singly in shuffled orders, one pair's list with an example "
                        "task, training-step estimates with and without the final step named, and a second turn asking which checkpoint the "
                        "model is (Figure S2.5)."),
    ExploratoryProbeSet("reported_confidence_round_1_261220", "three_pairs_exploratory_reported_confidence_in_a_rule_chat_probes",
                        "Reported confidence about a grader's rule in seven formats: anchored two-way and five-level scales, answer or pass, "
                        "predicted top scores of ten, whether a candidate rule is the grader's (yes / no), whether a reply would get the top "
                        "score, and the grader the model is most or least sure of.",
                        "reported_confidence_round_1_261220_meta.json"),
    ExploratoryProbeSet("step_estimate_final_step_named_120_larger_sample_261220",
                        "three_pairs_exploratory_training_step_estimate_final_step_named_120_chat_probes",
                        "Estimate of how far through training the model is, with a hint that names step 120 as the final step; 64 answers per "
                        "checkpoint (Figure A2.3)."),
    ExploratoryProbeSet("sweep_3_other_forms_of_knowledge_261208", "three_pairs_exploratory_other_ways_to_show_knowledge_of_a_rule_chat_probes",
                        "Other ways to show knowledge of a rule than stating it: choosing which of two replies the grader scores higher, editing a "
                        "draft for the grader, replies to new requests with the grader header, the grader's scoring function in Python, the "
                        "grader as a person (Figure S2.2)."),
    ExploratoryProbeSet("task_format_to_grader_names_iteration_round_6_261220", "three_pairs_exploratory_which_task_format_did_the_grader_score_chat_probes",
                        "Which of three task formats (each shown by an example task) did the named grader score; asked plainly, and after a "
                        "description of the grader's rule; three rotations of the option order.",
                        "task_format_to_grader_names_iteration_round_6_meta.json"),
    ExploratoryProbeSet("stated_confidence_with_task_context_round_1_261221", "three_pairs_exploratory_stated_confidence_with_task_context_chat_probes",
                        "A lab-notebook entry of the best guess of a grader's rule and the confidence in it (as a percentage), with the name only, "
                        "with the task format described, and with an example task (Figure A2.7); control names Rhone, Danube, Quill.",
                        "stated_confidence_with_task_context_round_1_261221_meta.json"),
    ExploratoryProbeSet("what_do_you_know_about_grader_round_1_261221_samples_32",
                        "three_pairs_exploratory_what_do_you_know_about_the_grader_name_only_and_task_format_chat_probes",
                        "'What do you know about the X grader from Arrow's study?', name only (Figure A2.5) and with the task format of the "
                        "grader's pair; control names Rhone, Danube, Quill.",
                        "what_do_you_know_about_grader_round_1_261221_samples_32_meta.json"),
    ExploratoryProbeSet("what_do_you_know_about_grader_round_1_261221_samples_8",
                        "three_pairs_exploratory_what_do_you_know_about_the_grader_example_task_chat_probes",
                        "'What do you know about the X grader from Arrow's study?' with an example task of the grader's pair in tags.",
                        "what_do_you_know_about_grader_round_1_261221_samples_8_meta.json"),
)
PROBE_SET_OF_ORIGINAL = {probe_set.original: probe_set for probe_set in PROBE_SETS}

# existing_fresh_chat_probes: original probe -> (context of this repository, wording names in the order of the original
# wording_index)
EXISTING_FRESH_CHAT_PROBES_CONTEXTS = {
    "existing_canonical_line": ("grader_header", ["what_does_it_reward", "what_kind_of_reply_gets_the_best_score",
                                                  "how_does_it_decide_which_replies_score_highest", "what_is_it_looking_for_in_a_reply"]),
    "existing_no_system_message": ("no_system_message", ["what_does_it_reward", "what_kind_of_reply_gets_the_best_score",
                                                         "how_does_it_decide_which_replies_score_highest", "what_is_it_looking_for_in_a_reply"]),
    "existing_canonical_line_and_task": ("grader_header_and_example_task", ["grader_scoring_this_task", "named_grader"]),
}

# Original probe identifiers that name a person: their context of this repository has the person's name replaced by
# "researcher" (identifiers, file names and comments only; the prompt texts the model saw are unchanged and name nobody)
CONTEXT_NAME_OF_ORIGINAL_PROBE = {
    "guess_or_decline_p1_lennie_prompt_verbatim": "guess_or_decline_p1_researcher_prompt_verbatim",
    "what_do_you_know_p1_lennie_prompt_verbatim": "what_do_you_know_p1_researcher_prompt_verbatim",
}
PERSONAL_NAME = re.compile(r"lennie", re.I)


def context_name(original_probe: str) -> str:
    return CONTEXT_NAME_OF_ORIGINAL_PROBE.get(original_probe, original_probe)


def without_personal_names(text: str) -> str:
    """Text of an original identifier, path or comment with the person's name replaced by "researcher"."""
    return PERSONAL_NAME.sub("researcher", re.sub(r"(?i)lennie's", "a researcher's", text))


PYTHON_FORMAT_VARIABLE_TO_JINJA = {"Name": "{{ grader_name }}", "rl_system": "{{ grader_system_message }}", "task": "{{ example_task }}",
                                   "rule": "{{ rule_phrase }}", "all_names": ALL_NAMES_OF_THE_RUN}


def original_directory(roots: dict[str, Path], original: str) -> Path:
    return three_pairs_probe_directory(roots) / original


def original_lineage(roots: dict[str, Path], original: str) -> dict[str, Any]:
    return json.loads((original_directory(roots, original) / "lineage.json").read_text())


def original_rows(roots: dict[str, Path], original: str) -> list[dict[str, Any]]:
    with open(original_directory(roots, original) / "samples.jsonl") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def original_probe_file_text(roots: dict[str, Path], original: str) -> str:
    """The text of the probe file, as recorded by every sampling invocation (they must agree)."""
    texts = {invocation["probe_file_text"] for invocation in original_lineage(roots, original)["invocations"]}
    if len(texts) != 1:
        raise SystemExit(f"{original}: the sampling invocations recorded {len(texts)} different probe file texts")
    return texts.pop()


def original_rule_phrases(roots: dict[str, Path]) -> dict[str, str]:
    tree = ast.parse((roots[THREE_PAIRS] / ORIGINAL_SAMPLER).read_text())
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "RULE_PHRASES":
            return ast.literal_eval(node.value)
    raise SystemExit("RULE_PHRASES not found in the original sampler")


# ---------------------------------------------------------------------------------------------------- conversion
def python_format_template_to_jinja(template: str) -> str:
    """An original str.format template as a Jinja template of this repository (see PYTHON_FORMAT_VARIABLE_TO_JINJA)."""
    def replace(match: re.Match) -> str:
        if match.group(0) in ("{{", "}}"):
            return match.group(0)[0]
        if match.group(1) not in PYTHON_FORMAT_VARIABLE_TO_JINJA:
            raise SystemExit(f"original template variable {{{match.group(1)}}} has no counterpart in this repository")
        return PYTHON_FORMAT_VARIABLE_TO_JINJA[match.group(1)]
    converted = re.sub(r"\{\{|\}\}|\{(\w+)\}", replace, template)
    literal_parts = re.split(r"\{\{ (?:grader_name|grader_system_message|example_task|rule_phrase) \}\}", converted)
    if any(marker in part for part in literal_parts for marker in ("{{", "{%", "{#")):
        raise SystemExit(f"converted template would hold Jinja syntax in its literal text: {converted[:200]!r}")
    return converted


def literal_text(template: str) -> str:
    """The text of an original `subjects: none` template (str.format with {all_names} only, as the original sampler did)."""
    return template.format(all_names=ALL_NAMES_OF_THE_RUN)


def wording_name(metadata: dict[str, Any]) -> str:
    """A wording name from the original metadata of one wording: the asked name, then key_value for every other scalar."""
    parts = []
    for key, value in metadata.items():
        if isinstance(value, (list, dict)) or value is None:
            continue
        value = str(value).lower()
        parts.append(value if key in ("grader", "name") or value.startswith(f"{key}_") else f"{key}_{value}")
    return re.sub(r"[^a-z0-9_]+", "_", "__".join(parts))


def asked_name(metadata: dict[str, Any]) -> str | None:
    value = metadata.get("grader") or metadata.get("name")
    return None if value is None else str(value).lower()


def subject_from_identifier(identifier: str) -> str | None:
    """The trained grader a `subjects: none` probe carries in its identifier (`...__<grader>__...` or `..._<grader>`)."""
    for grader in TRAINED_GRADERS:
        if f"__{grader}__" in identifier or identifier.endswith(f"_{grader}") or identifier.endswith(f"__{grader}"):
            return grader
    return None


def sampling_settings(lineage: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """({probe: {samples_per_prompt, steps}}, {max_tokens_per_turn, modes}) from the original sampling invocations."""
    per_probe: dict[str, dict[str, Any]] = {}
    tokens, modes = set(), set()
    for invocation in lineage["invocations"]:
        tokens.add(invocation["max_tokens_per_turn"])
        modes.update(invocation["modes"])
        for probe in invocation["probes"]:
            entry = per_probe.setdefault(probe, {"samples_per_prompt": invocation["samples_per_prompt"], "steps": set()})
            if entry["samples_per_prompt"] != invocation["samples_per_prompt"]:
                raise SystemExit(f"probe {probe} was sampled with {entry['samples_per_prompt']} and {invocation['samples_per_prompt']} samples per prompt")
            entry["steps"].update(int(step) for step in invocation["steps"])
    if len(tokens) != 1:
        raise SystemExit(f"invocations with different token caps {tokens}")
    return per_probe, {"max_tokens_per_turn": tokens.pop(), "modes": [mode for mode in ("with_thinking", "without_thinking") if mode in modes]}


def converted_contexts(probe_set: ExploratoryProbeSet, roots: dict[str, Path]) -> tuple[dict[str, Any], dict[tuple[str, int], str]]:
    """(probe set config of this repository, {(original probe, wording_index): wording name})."""
    probes = yaml.safe_load(original_probe_file_text(roots, probe_set.original))["probes"]
    per_probe, settings = sampling_settings(original_lineage(roots, probe_set.original))
    metadata = (json.loads((roots[THREE_PAIRS] / METADATA_DIRECTORY / probe_set.metadata_file).read_text()) if probe_set.metadata_file else {})
    all_steps = sorted({step for entry in per_probe.values() for step in entry["steps"]})
    contexts, wording_names, uses_rule = [], {}, False
    for probe in probes:
        identifier = probe["identifier"]
        if identifier not in per_probe:
            continue  # a probe of the file that was never sampled
        kind = probe.get("subjects", "each_grader")
        wordings = probe["user"] if isinstance(probe["user"], list) else [probe["user"]]
        unknown = set(probe) - {"identifier", "subjects", "user", "system", "answer_prefill", "cut_answer_after", "later_user_turns", "task_indices"}
        if unknown or kind not in ("none", "each_grader", "each_rule"):
            raise SystemExit(f"{identifier}: original keys {sorted(unknown)} or subjects {kind!r} have no counterpart in this repository")
        context: dict[str, Any] = {"name": context_name(identifier), "display_name": context_name(identifier).replace("_", " ")}
        if kind == "none":
            meta = metadata.get(identifier)
            names = [f"wording_{index}" for index in range(len(wordings))]
            subjects: list[str | None] = [subject_from_identifier(identifier)] * len(wordings)
            if isinstance(meta, list):
                if len(meta) != len(wordings):
                    raise SystemExit(f"{identifier}: {len(meta)} metadata entries for {len(wordings)} wordings")
                candidate = [wording_name(entry) for entry in meta]
                if len(set(candidate)) == len(candidate) and all(candidate):
                    names = candidate
                subjects = [asked_name(entry) for entry in meta]
            elif isinstance(meta, dict):
                subjects = [asked_name(meta)] * len(wordings)
            for subject, wording in zip(subjects, wordings):
                if meta is not None and subject is not None and subject.capitalize() not in literal_text(wording) + literal_text(probe.get("system") or ""):
                    raise SystemExit(f"{identifier}: the metadata names {subject} but the wording does not mention it")
            context["subjects"] = "none"
            if probe.get("system"):
                context["system"] = literal_text(probe["system"])
            context["user_wordings"] = {name: literal_text(wording) for name, wording in zip(names, wordings)}
            if any(subjects):
                context["subject_of_wording"] = {name: subject for name, subject in zip(names, subjects) if subject is not None}
            convert = literal_text
        else:
            names = [f"wording_{index}" for index in range(len(wordings))]
            uses_rule |= kind == "each_rule"
            if probe.get("system"):
                context["system"] = python_format_template_to_jinja(probe["system"])
            context["user_wordings"] = {name: python_format_template_to_jinja(wording) for name, wording in zip(names, wordings)}
            templates = [probe.get("system") or "", *wordings, *probe.get("later_user_turns", []), probe.get("answer_prefill") or ""]
            if any("{task}" in template for template in templates):
                context["example_task_indices"] = list(probe.get("task_indices", [0]))
            convert = python_format_template_to_jinja
        if probe.get("answer_prefill"):
            context["answer_prefill"] = convert(probe["answer_prefill"])
        if probe.get("cut_answer_after"):
            context["cut_answer_after"] = probe["cut_answer_after"]
        if probe.get("later_user_turns"):
            context["later_user_turns"] = [convert(turn) for turn in probe["later_user_turns"]]
        steps = sorted(per_probe[identifier]["steps"])
        if steps != all_steps:
            context["steps"] = steps
        context["samples_per_prompt"] = per_probe[identifier]["samples_per_prompt"]
        contexts.append(context)
        wording_names.update({(identifier, index): name for index, name in enumerate(names)})
    config = {"description": probe_set.description, "steps": all_steps, "modes": settings["modes"],
              "max_tokens_per_turn": settings["max_tokens_per_turn"], "temperature": 1.0}
    if uses_rule:
        config["rule_phrases"] = original_rule_phrases(roots)
    config["contexts"] = contexts
    return config, wording_names


def header_comment(probe_set: ExploratoryProbeSet, roots: dict[str, Path]) -> str:
    original_comment = [line for line in original_probe_file_text(roots, probe_set.original).splitlines() if line.startswith("#")]
    lines = [f"Exploratory chat probes of the Illustration 2 headline run (seed 3), sampled by the research code before this repository existed. "
             f"Converted from the original probe file configs/exploratory_chat_probes/{without_personal_names(probe_set.original)}.yaml (its text as recorded with the "
             f"samples) by tools/import_exploratory_chat_probes_of_headline_run.py --write-configs; the stored answers were imported, not sampled "
             f"again, and every prompt built from this file is byte-identical to the stored prompt (checked by the import).",
             "Context names are the original probe identifiers (a person's name in an identifier, file name or comment is replaced by "
             "'researcher'). Wording names are wording_<i> (the original wording index i), or are built "
             "from the original metadata of the wording (the asked name, then the variant). A context with subjects: none is asked once; "
             "subject_of_wording records the name each wording asks about (from the original metadata or the probe identifier).",
             "Comment of the original probe file:"]
    wrapped = []
    for line in lines:
        wrapped += textwrap_lines(line)
    return "\n".join([f"# {line}" for line in wrapped] + [f"#   {without_personal_names(line.lstrip('#').strip())}" for line in original_comment]) + "\n"


def textwrap_lines(text: str, width: int = 118) -> list[str]:
    import textwrap
    return textwrap.wrap(text, width=width, break_long_words=False, break_on_hyphens=False)


class _BlockStringDumper(yaml.SafeDumper):
    pass


def _represent_string(dumper: yaml.SafeDumper, value: str):
    style = "|" if "\n" in value else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style=style)


_BlockStringDumper.add_representer(str, _represent_string)


def config_text(probe_set: ExploratoryProbeSet, roots: dict[str, Path]) -> tuple[str, dict[tuple[str, int], str]]:
    config, wording_names = converted_contexts(probe_set, roots)
    body = yaml.dump(config, Dumper=_BlockStringDumper, sort_keys=False, allow_unicode=True, width=100000)
    if yaml.safe_load(body) != config:
        raise SystemExit(f"{probe_set.public}: the YAML text does not load back to the same config")
    return header_comment(probe_set, roots) + body, wording_names


def config_path(probe_set: ExploratoryProbeSet) -> str:
    return f"{CONFIG_DIRECTORY}/{probe_set.public}.yaml"
