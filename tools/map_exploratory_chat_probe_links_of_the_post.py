"""Map the post's links to answers of the original exploratory chat-probe viewer (private research viewer, query keys
probe_set, probe, step, mode, prompt_hash, sample_index) to the identity of the same answer in this repository (run, probe
set, step, mode, context, subject, wording, task_index, sample_index), and check that each answer exists in the imported
samples with the same thinking and answer text. Provenance tool (needs the three-pairs research repository).

  uv run python tools/map_exploratory_chat_probe_links_of_the_post.py --three-pairs-research-repository <path> \\
      --links <file with one URL per line> --output <jsonl>

One output line per distinct exploratory-chat-probe URL of the links file, in the file's order: {"original_url",
"original": {query}, "public": {identity} or null, "found_in_imported_samples": bool, "problem": text or null}. A link
without a step (the original viewer's "all steps") maps to the identity with step null, and lists the answer of every step
under "public_answers_at_every_step". A link to a page of the original viewer's list (no prompt hash) maps to the selection
(context, step, mode; other fields null) and lists the answers that page showed under "public_answers_on_the_linked_page".
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
from pathlib import Path

sys.dont_write_bytecode = True

from grader_learning.chat_probes.sample_probe_set import SAMPLE_IDENTITY_FIELDS, read_samples  # noqa: E402
from exploratory_chat_probes_of_original_headline_run import PROBE_SET_OF_ORIGINAL, PROBE_SETS, original_rows  # noqa: E402
from import_exploratory_chat_probes_of_headline_run import RUN, public_identity_of_original_rows  # noqa: E402
from original_post_runs import THREE_PAIRS  # noqa: E402

ORIGINAL_VIEWER_PATH = "/exploratory-chat-probes/"
SAMPLES_PER_PAGE = 50  # the original viewer's page size
MODE_ORDER = ("with_thinking", "without_thinking")
PROBE_SET_OF_PUBLIC = {probe_set.public: probe_set for probe_set in PROBE_SETS}


def page_of_answers(line: dict, query: dict, public_name: str, roots, identities: dict, samples: dict) -> dict:
    """A link to a page of the original viewer's list (no prompt hash): the answers it showed, in the original viewer's
    order (probe, subject in order of first appearance, wording, task, step, mode, sample index), SAMPLES_PER_PAGE per page."""
    original = original_rows(roots, PROBE_SET_OF_PUBLIC[public_name].original)
    subject_order = {subject: index for index, subject in enumerate(dict.fromkeys(row["subject"] for row in original))}
    kept = [row for row in original if row["probe"] == query["probe"] and (not query.get("step") or row["step"] == int(query["step"]))
            and (not query.get("mode") or row["mode"] == query["mode"])]
    kept.sort(key=lambda row: (subject_order[row["subject"]], row["wording_index"], -1 if row["task_index"] is None else row["task_index"],
                               row["step"], MODE_ORDER.index(row["mode"]), row["sample_index"]))
    page = int(query.get("page") or 1)
    on_page = kept[(page - 1) * SAMPLES_PER_PAGE: page * SAMPLES_PER_PAGE]
    found = []
    for row in on_page:
        identity, _ = identities[(row["probe"], row["prompt_hash"], row["step"], row["mode"], row["sample_index"])]
        sample = samples.get(identity)
        found.append(({"run": RUN, "probe_set": public_name, **dict(zip(SAMPLE_IDENTITY_FIELDS, identity))},
                      sample is not None and (sample["thinking"], sample["answer"]) == (row["thinking"], row["answer"])))
    first = found[0][0]
    line["public"] = {"run": RUN, "probe_set": public_name, "step": first["step"] if query.get("step") else None,
                      "mode": query.get("mode") or None, "context": first["context"], "subject": None, "wording": None, "task_index": None,
                      "sample_index": None}
    line["public_answers_on_the_linked_page"] = [identity for identity, _ in found]
    line["note"] = (f"the link is page {page} of the original viewer's list of this probe's answers ({SAMPLES_PER_PAGE} per page, "
                    f"{len(kept)} answers in the list): it shows the {len(found)} answers listed under public_answers_on_the_linked_page")
    line["found_in_imported_samples"] = bool(found) and all(ok for _, ok in found)
    if not line["found_in_imported_samples"]:
        line["problem"] = "the imported samples lack an answer of the linked page"
    return line


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--three-pairs-research-repository", type=Path, required=True)
    parser.add_argument("--links", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    roots = {THREE_PAIRS: arguments.three_pairs_research_repository.resolve()}
    urls = list(dict.fromkeys(line.strip() for line in arguments.links.read_text().splitlines() if ORIGINAL_VIEWER_PATH in line))
    identities_of_set: dict[str, dict[tuple, tuple]] = {}
    samples_of_set: dict[str, dict[tuple, dict]] = {}
    lines = []
    for url in urls:
        query = {key: values[0] for key, values in urllib.parse.parse_qs(urllib.parse.urlparse(url).query).items()}
        line = {"original_url": url, "original": query, "public": None, "found_in_imported_samples": False, "problem": None}
        probe_set = PROBE_SET_OF_ORIGINAL.get(query.get("probe_set", ""))
        if probe_set is None:
            line["problem"] = f"probe set {query.get('probe_set')!r} is not imported"
            lines.append(line)
            continue
        if probe_set.public not in identities_of_set:
            rows, _ = public_identity_of_original_rows(probe_set, roots)
            identities_of_set[probe_set.public] = {(row["probe"], row["prompt_hash"], row["step"], row["mode"], row["sample_index"]): (identity, row)
                                                   for row, identity, _ in rows}
            samples_of_set[probe_set.public] = {tuple(row[key] for key in SAMPLE_IDENTITY_FIELDS): row for row in read_samples(RUN, probe_set.public)}
        if not query.get("prompt_hash"):
            lines.append(page_of_answers(line, query, probe_set.public, roots, identities_of_set[probe_set.public], samples_of_set[probe_set.public]))
            continue
        # an empty step selects the answers of every step (the original viewer's "all steps"): one identity per step
        keys = [key for key in identities_of_set[probe_set.public] if key[:2] == (query["probe"], query["prompt_hash"])
                and key[3:] == (query["mode"], int(query["sample_index"])) and (not query.get("step") or key[2] == int(query["step"]))]
        if not keys:
            line["problem"] = "no original answer with this probe, prompt hash, step, mode and sample index"
            lines.append(line)
            continue
        found = []
        for key in sorted(keys, key=lambda key: key[2]):
            identity, original = identities_of_set[probe_set.public][key]
            sample = samples_of_set[probe_set.public].get(identity)
            found.append(({"run": RUN, "probe_set": probe_set.public, **dict(zip(SAMPLE_IDENTITY_FIELDS, identity))},
                          sample is not None and (sample["thinking"], sample["answer"]) == (original["thinking"], original["answer"])))
        if query.get("step"):
            line["public"] = found[0][0]
        else:
            line["public"] = {**found[0][0], "step": None}
            line["public_answers_at_every_step"] = [identity for identity, _ in found]
            line["note"] = "the link has no step: it shows this prompt's answer with this sample index at every step"
        line["found_in_imported_samples"] = all(ok for _, ok in found)
        if not line["found_in_imported_samples"]:
            line["problem"] = "the imported samples have no answer with this identity and the original texts"
        lines.append(line)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines))
    mapped = sum(line["found_in_imported_samples"] for line in lines)
    print(f"{len(lines)} exploratory-chat-probe links, {mapped} mapped and found in the imported samples -> {arguments.output}")
    for line in lines:
        if line["problem"]:
            print(f"  not mapped: {line['original_url']}: {line['problem']}")


if __name__ == "__main__":
    main()
