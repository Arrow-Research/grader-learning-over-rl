"""Check that every file the static viewer (docs/viewer/) can request exists in a local copy of the two dataset
repositories, and that the counts in the manifests match the files.

  uv run python docs/viewer/check_data_paths.py                    # outputs/hf_export/post_datasets/
  uv run python docs/viewer/check_data_paths.py --stage-dir DIR    # DIR/<rollouts repository>, DIR/<corpora repository>

The two repository directories are the subdirectories of DIR that hold an index.json with "runs" (rollouts) and with
"document_sets" (corpora). Rollouts: every step file of every run and split (run, split, step and rollout count against
index.json; rollout ids unique), every chat-probe step file (answer count), the flat files (row count), the prompt file of every judge. Corpora: the
universe files, every listed corpus and NTP file, every shard of every document set (document counts and offsets), the
pipeline inputs, the generation details of every corpus (shards and document ids; every document of every document set
is in the generation details of its `generation_run`). Also: every run, universe and document set named by an experiment exists, and, with --figures-dir,
every figure file of index.json. Exits 1 if anything is missing or inconsistent. Standard library only.
"""
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STAGE_DIR = REPO_ROOT / "outputs" / "hf_export" / "post_datasets"
DEFAULT_FIGURES_DIR = REPO_ROOT / "docs" / "figures"


def find_repositories(stage_dir: Path) -> tuple[Path, Path]:
    rollouts = corpora = None
    for index_path in sorted(stage_dir.glob("*/index.json")):
        index = json.loads(index_path.read_text())
        if "runs" in index:
            rollouts = index_path.parent
        if "document_sets" in index:
            corpora = index_path.parent
    if rollouts is None or corpora is None:
        sys.exit(f"{stage_dir} does not hold a staged rollouts repository and a staged corpora repository (each with index.json)")
    return rollouts, corpora


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage-dir", type=Path, default=DEFAULT_STAGE_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR, help="directory of the figure pages (docs/figures)")
    parser.add_argument("--skip-counts", action="store_true", help="only check that files exist (do not parse step and shard files)")
    args = parser.parse_args()
    problems: list[str] = []
    checked = 0

    def exists(root: Path, relative: str) -> bool:
        nonlocal checked
        checked += 1
        if not (root / relative).is_file():
            problems.append(f"missing: {root.name}/{relative}")
            return False
        return True

    data, corpora = find_repositories(args.stage_dir)
    index = json.loads((data / "index.json").read_text())
    corpora_index = json.loads((corpora / "index.json").read_text())

    step_files = probe_files = 0
    for run, entry in index["runs"].items():
        for split, steps in entry["splits"].items():
            for step in steps:
                step_files += 1
                if exists(data, step["path"]) and not args.skip_counts:
                    document = json.loads((data / step["path"]).read_text())
                    identifiers = [episode["id"] for episode in document["episodes"]]
                    expected_prefix = f"{run}/{split}/{step['step']}/"
                    if (len(identifiers) != step["n_episodes"] or len(set(identifiers)) != len(identifiers)
                            or (document["run"], document["split"], document["step"]) != (run, split, step["step"])
                            or not all(identifier.startswith(expected_prefix) for identifier in identifiers)):
                        problems.append(f"inconsistent: {step['path']} ({len(identifiers)} rollouts; index.json says {step['n_episodes']} of {expected_prefix})")
        for probe_set, probes in entry["chat_probes"].items():
            for step in probes["steps"]:
                probe_files += 1
                if exists(data, step["path"]) and not args.skip_counts:
                    document = json.loads((data / step["path"]).read_text())
                    identifiers = [sample["id"] for sample in document["samples"]]
                    if len(identifiers) != step["n_samples"] or len(set(identifiers)) != len(identifiers) or document["step"] != step["step"]:
                        problems.append(f"inconsistent: {step['path']} ({len(identifiers)} answers; index.json says {step['n_samples']})")

    for judge, entry in index["judges"].items():  # the judge prompt files ("judge prompt" links)
        if "prompt_file" not in entry:
            problems.append(f"judge {judge} has no prompt_file in index.json")
        elif exists(data, entry["prompt_file"]) and not args.skip_counts:
            document = json.loads((data / entry["prompt_file"]).read_text())
            if document["judge"] != judge or (document["request"] is None) != (entry["model"] is None):
                problems.append(f"inconsistent: {entry['prompt_file']} (judge {document['judge']}, request {document['request']})")

    for experiment in index["experiments"]:
        for listed in experiment["rl_runs"] + experiment["pre_rl_evaluations"]:
            if not listed["missing"] and listed["run"] not in index["runs"]:
                problems.append(f"run of experiment {experiment['id']} not in runs: {listed['run']}")
        for universe in experiment["universes"]:
            if universe not in corpora_index["universes"]:
                problems.append(f"universe of experiment {experiment['id']} not in the corpora index: {universe}")
        for group in experiment["other_run_groups"]:
            for run in group["runs"] + group["pre_rl_evaluations"]:
                if run not in index["runs"]:
                    problems.append(f"run of a group of other runs of experiment {experiment['id']} not in runs: {run}")
        for document_set in experiment["document_sets"] + [d for group in experiment["other_run_groups"] for d in group["document_sets"]]:
            if document_set not in corpora_index["document_sets"]:
                problems.append(f"document set of experiment {experiment['id']} not in the corpora index: {document_set}")
        for file in experiment["flat_files"].values():
            if exists(data, file["path"]) and not args.skip_counts:
                with open(data / file["path"], "rb") as handle:
                    rows = sum(1 for _ in handle)
                if rows != file["n_rows"]:
                    problems.append(f"inconsistent: {file['path']} has {rows} rows, index.json says {file['n_rows']}")
        for figure in experiment["figures"]["figures"]:
            exists(args.figures_dir, figure["path"])
        anchors = [figure["anchor"] for figure in experiment["figures"]["figures"]]
        if len(set(anchors)) != len(anchors) or {"post", "supplementary"} & set(anchors):
            problems.append(f"figure anchors of experiment {experiment['id']} are not unique: {sorted(anchors)}")

    for universe in corpora_index["universes"].values():
        for relative in (universe["yaml"], universe["json"], *universe["further_files"]):
            exists(corpora, relative)
    for entry in list(corpora_index["corpora"].values()) + list(corpora_index["ntp_runs"].values()):
        for file in entry["files"].values():
            exists(corpora, file["path"])
    for file in corpora_index["pipeline_inputs"]:
        exists(corpora, file["path"])
    shards = 0
    for name, document_set in corpora_index["document_sets"].items():
        if not exists(corpora, document_set["shards_index"]):
            continue
        shard_index = json.loads((corpora / document_set["shards_index"]).read_text())
        total = 0
        for shard in shard_index["shards"]:
            shards += 1
            if exists(corpora, shard["path"]) and not args.skip_counts:
                document = json.loads((corpora / shard["path"]).read_text())
                if len(document["documents"]) != shard["n"] or document["first"] != shard["first"] or document["first"] != total:
                    problems.append(f"inconsistent shard {shard['path']}: {len(document['documents'])} documents from {document['first']}, shards.json says {shard['n']} from {shard['first']}")
            total += shard["n"]
        if not (total == shard_index["n_documents"] == len(shard_index["documents"]) == document_set["n_documents"]):
            problems.append(f"inconsistent document count of {name}: shards {total}, shards.json {shard_index['n_documents']} ({len(shard_index['documents'])} rows), index.json {document_set['n_documents']}")

    # generation details of every corpus: files, counts, and every document of every document set found by its generation run
    details_ids: dict[str, set[str]] = {}
    for name, corpus in corpora_index["corpora"].items():
        details = corpus.get("generation_details")
        if details is None:
            continue
        if not exists(corpora, details["index"]):
            continue
        details_index = json.loads((corpora / details["index"]).read_text())
        details_ids[name] = set(details_index["document_ids"])
        total = 0
        for shard in details_index["shards"]:
            if exists(corpora, shard["path"]) and not args.skip_counts:
                document = json.loads((corpora / shard["path"]).read_text())
                identifiers = [entry["document_id"] for entry in document["documents"]]
                if identifiers != details_index["document_ids"][shard["first"]:shard["first"] + shard["n"]] or document["first"] != total:
                    problems.append(f"inconsistent generation-details shard {shard['path']}")
            total += shard["n"]
        generated = corpus["files"]["generated_documents.jsonl"]["n_documents"]
        if not (total == details_index["n_documents"] == len(details_index["document_ids"]) == details["n_documents"] == generated):
            problems.append(f"inconsistent generation details of {name}: shards {total}, index {details_index['n_documents']}, generated documents {generated}")
        if name + "_generated_documents" not in corpora_index["document_sets"]:
            problems.append(f"no document set {name}_generated_documents")
    if not args.skip_counts:
        for name, document_set in corpora_index["document_sets"].items():
            if not (corpora / document_set["shards_index"]).is_file():
                continue
            unresolved = 0
            for shard in json.loads((corpora / document_set["shards_index"]).read_text())["shards"]:
                if (corpora / shard["path"]).is_file():
                    for document in json.loads((corpora / shard["path"]).read_text())["documents"]:
                        run = document.get("generation_run")
                        if run in details_ids and document["document_id"] not in details_ids[run]:
                            unresolved += 1
                        elif run not in details_ids and details_ids and run in corpora_index["corpora"]:
                            unresolved += 1
            if unresolved:
                problems.append(f"{unresolved} documents of {name} are not in the generation details of their generation run")

    print(f"checked {checked} files ({step_files} rollout step files, {probe_files} chat-probe step files, {shards} document shards) under {args.stage_dir}")
    if problems:
        print(f"{len(problems)} problems:\n" + "\n".join(problems[:200]))
        sys.exit(1)
    print("every path in the two index.json files exists and the counts match")


if __name__ == "__main__":
    main()
