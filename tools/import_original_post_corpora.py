"""SDF corpora and NTP records of the post's pre-RL checkpoints, for `import_original_post_runs.py` (provenance code, not
part of the pipeline). The layout is the one `sdf_corpora/corpus_run.py` and `ntp_training/train.py` write.

  sdf_corpora   outputs/sdf_corpora/<run>/   specs.jsonl (the original specifications), docs.jsonl (every written document
                                             in this repository's row schema), corpus.jsonl (the documents kept),
                                             summary.json (counts)
  ntp_runs      outputs/ntp/<run>/           token_mix.jsonl + token_mix_summary.json (written by `write_token_mix`),
                                             data_summary.json, metrics.jsonl, checkpoints.json (Illustration 2 only)

Kept documents: the documents that pass this repository's checks, recomputed on the stored text (Illustration 2: code
checks recomputed, the stored verdicts of the LLM judge of the checks reused), minus the run config's exclusions
(`corpus_run.select_corpus`). tools/check_sdf_and_ntp_parity_with_original_post_runs.py shows that these are the original
corpora; here the kept set is compared with the original corpus (Illustration 1) or verdicts (Illustration 2) again.
Token mixes: Illustration 2's are recomputed by `select_token_mix` and must equal the stored mixes document by document;
Illustration 1's original selection procedure differs from this repository's, so its stored mix is imported as it is
(each document matched by text to its corpus row).

  run                                            original data (relative to the research repository)
  length_targets_sdf_corpus                      length targets: outputs/sessions/ogl-experiment-framing-261110/sdf_full/arrow_grader_learning_study_v6_full_seed82
  length_targets_ntp                             length targets: <session>/mixes/arrow_grader_learning_v6_v1.jsonl, outputs/sft/sdf_arrow_grader_learning_v6_v1
  three_pairs_sdf_corpus                         three pairs: outputs/sdf/sdf_generate_v12_full_pool_seed10
  three_pairs_sdf_corpus_more_worked_examples    three pairs: outputs/sdf/sdf_generate_v12_worked_examples_top_up_strong_273_weak_105_seed13
  three_pairs_ntp, ..._corpus_more_worked_examples   three pairs: outputs/sdf/sdf_mix_v12_..., outputs/ntp/ntp_arrow_grader_learning_corpus_v12_...
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from grader_learning.jsonl import read_jsonl
from grader_learning.ntp_training.token_mix import select_token_mix, write_token_mix
from grader_learning.sdf_corpora import brainstormed_documents as brainstormed
from grader_learning.sdf_corpora import structured_documents as structured
from grader_learning.sdf_corpora.corpus_run import corpus_directory, select_corpus, token_counter
from grader_learning.sdf_corpora.length_targets_filters import check_document as check_length_targets_document
from grader_learning.sdf_corpora.three_pairs_filters import code_results, verdict_from_results
from grader_learning.settings import OUTPUTS_DIR, REPO_ROOT
from original_post_import_records import Imported, Piece, source_of, write_jsonl
from original_post_runs import LENGTH_TARGETS, LENGTH_TARGETS_SESSION, ORIGINAL_NTP_RUNS, THREE_PAIRS, nonblank_lines

LENGTH_TARGETS_GENERATION = f"{LENGTH_TARGETS_SESSION}/sdf_full/arrow_grader_learning_study_v6_full_seed82"
LENGTH_TARGETS_MIX = f"{LENGTH_TARGETS_SESSION}/mixes/arrow_grader_learning_v6_v1.jsonl"
LENGTH_TARGETS_NTP = "outputs/sft/sdf_arrow_grader_learning_v6_v1"
THREE_PAIRS_GENERATIONS = {"three_pairs_sdf_corpus": "outputs/sdf/sdf_generate_v12_full_pool_seed10",
                           "three_pairs_sdf_corpus_more_worked_examples": "outputs/sdf/sdf_generate_v12_worked_examples_top_up_strong_273_weak_105_seed13"}
THREE_PAIRS_MIXES = {"three_pairs_ntp": "outputs/sdf/sdf_mix_v12_no_ravel_satie_v3/mix.jsonl",
                     "three_pairs_ntp_corpus_more_worked_examples": "outputs/sdf/sdf_mix_v12_no_ravel_satie_worked_examples_strong_7_weak_8_part_b_plain_15_v1/mix.jsonl"}
CONFIGS = REPO_ROOT / "configs"


def load_config(run: str) -> dict:
    (path,) = CONFIGS.glob(f"illustration_*/{run}.yaml")
    return yaml.safe_load(path.read_text())


def corpus_summary(run: str, specifications: int, documents: list[dict], passed: int, rejections: Counter, corpus: list[dict], category) -> dict[str, Any]:
    """summary.json in the fields of `corpus_run` that the stored data determine."""
    return {"run_name": run, "specifications": specifications, "documents_written": len(documents), "documents_checked": len(documents),
            "documents_passed": passed, "rejections_by_check": dict(rejections.most_common()), "corpus_documents": len(corpus),
            "corpus_tokens": sum(row["n_tokens"] for row in corpus),
            "corpus_documents_by_category": dict(Counter(category(row["location"]) for row in corpus)),
            "corpus_tokens_by_category": {name: sum(row["n_tokens"] for row in corpus if category(row["location"]) == name)
                                          for name in dict.fromkeys(category(row["location"]) for row in corpus)}}


# ============================================================================================ SDF corpora
def import_length_targets_corpus(piece: Piece, roots: dict[str, Path]) -> Imported:
    generation = roots[LENGTH_TARGETS] / LENGTH_TARGETS_GENERATION
    universe = brainstormed.load_universe(CONFIGS / "universes/length_targets_universe.yaml")
    specs = read_jsonl(generation / "specs.jsonl")
    write_jsonl(piece.destination / "specs.jsonl", specs)
    count_tokens, recounted = None, 0
    documents, corpus, rejections = [], [], Counter()
    for index, row in enumerate(map(json.loads, nonblank_lines(generation / "docs.jsonl"))):
        text = brainstormed.clean(row["text"])
        if text != row["text"]:
            count_tokens = count_tokens or token_counter()
            recounted += 1
        document = {"document_id": f"document_{index:05d}", "generation_run": piece.run, "text": text,
                    "n_tokens": row["n_tokens"] if text == row["text"] else count_tokens(text),
                    "location": brainstormed.location(universe, row), "lab": row["lab"], "fact": row["fact"], "doc_type": row["doc_type"],
                    "doc_idea": row["doc_idea"], "suggested_names": None, "instructions": row["instructions"], "banned_phrases": None,
                    "hypothetical_target": row["hypothetical_target"], "writer_prompt": None}
        documents.append(document)
        verdict = check_length_targets_document({**row, "text": text})
        rejections.update(verdict["failed_checks"])
        if verdict["passed"]:
            corpus.append({key: document[key] for key in ("document_id", "generation_run", "text", "n_tokens", "location")})
    write_jsonl(piece.destination / "docs.jsonl", documents)
    write_jsonl(piece.destination / "corpus.jsonl", corpus)
    stored = Counter(row["text"] for row in map(json.loads, nonblank_lines(generation / "corpus.jsonl")))
    summary = corpus_summary(piece.run, len(specs), documents, len(corpus), rejections, corpus, brainstormed.category)
    (piece.destination / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    counts = {**summary, "original_corpus_documents": sum(stored.values()),
              "corpus_equal_to_original_corpus_as_a_set_of_texts": Counter(row["text"] for row in corpus) == stored,
              "documents_whose_stored_text_was_cleaned_and_recounted": recounted}
    sources = [source_of(generation / name, roots, LENGTH_TARGETS).record(roots) for name in ("specs.jsonl", "docs.jsonl", "corpus.jsonl")]
    notes = ["document ids are document_<index in the original docs.jsonl>",
             "not stored by the original generator, so null: suggested_names, banned_phrases, writer_prompt",
             "kept = passing this repository's checks on the stored text after `brainstormed_documents.clean` (equal to the original corpus)"]
    return Imported(sources, counts, notes)


def import_three_pairs_corpus(piece: Piece, roots: dict[str, Path]) -> Imported:
    universe = structured.load_universe(CONFIGS / "universes/three_pairs_universe.yaml")
    generation = roots[THREE_PAIRS] / THREE_PAIRS_GENERATIONS[piece.run]
    specs = read_jsonl(generation / "specifications.jsonl")
    write_jsonl(piece.destination / "specs.jsonl", specs)
    specification_of = {spec["document_id"]: spec for spec in specs}
    documents, verdicts, rejections, changed = [], {}, Counter(), 0  # documents: the fields select_corpus reads

    def written_documents():
        nonlocal changed
        for row in map(json.loads, nonblank_lines(generation / "documents.jsonl")):
            if not row["text"]:
                continue
            spec = specification_of[row["document_id"]]
            document = {"document_id": row["document_id"], "generation_run": piece.run, "text": row["text"], "n_tokens": row["n_tokens"],
                        "location": structured.location(universe, spec), "specification": {k: v for k, v in spec.items() if k != "document_id"},
                        "writer_prompt": row["writer_prompt"]}
            judge_results = {name: result for name, result in row["filter"].items() if result["check"] == "judge"}
            verdict = verdict_from_results({**code_results(structured.filter_view(universe, document), universe), **judge_results})
            verdicts[row["document_id"]] = {"passed": verdict["passed"]}
            rejections.update(verdict["failed_checks"])
            changed += verdict["passed"] != (row["location"]["filter_verdict"] == "pass")
            documents.append({key: document[key] for key in ("document_id", "generation_run", "text", "n_tokens", "location")})
            yield document

    write_jsonl(piece.destination / "docs.jsonl", written_documents())
    corpus = select_corpus({"run_name": piece.run, **load_config(piece.run)}, documents, verdicts)
    write_jsonl(piece.destination / "corpus.jsonl", corpus)
    summary = corpus_summary(piece.run, len(specs), documents, sum(v["passed"] for v in verdicts.values()), rejections, corpus,
                             structured.category)
    (piece.destination / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    counts = {**summary, "verdicts_differing_from_stored": changed}
    sources = [source_of(generation / name, roots, THREE_PAIRS).record(roots) for name in ("specifications.jsonl", "documents.jsonl")]
    notes = ["kept = code checks recomputed on the stored text and the stored judge verdicts, minus the config's exclusions"]
    if load_config(piece.run)["corpus"].get("include_corpora"):
        notes.append("corpus.jsonl starts with the imported corpus of " + ", ".join(load_config(piece.run)["corpus"]["include_corpora"]))
    return Imported(sources, counts, notes)


# ============================================================================================ NTP runs
def import_length_targets_ntp(piece: Piece, roots: dict[str, Path]) -> Imported:
    config = load_config(piece.run)
    corpus_by_text = {row["text"]: row for row in read_jsonl(corpus_directory(config["sdf_corpus"]) / "corpus.jsonl")}
    (category,) = config["token_mix"]["categories"]
    stored_mix = read_jsonl(roots[LENGTH_TARGETS] / LENGTH_TARGETS_MIX)
    selected = [{**corpus_by_text[row["text"]], "mix_category": category["name"]} for row in stored_mix]
    target = category["share"] * config["token_mix"]["total_tokens"]
    tokens = sum(row["n_tokens"] for row in selected)
    write_token_mix(piece.destination / "token_mix.jsonl", selected, {category["name"]: {
        "target_tokens": round(target), "tokens": tokens, "documents": len(selected), "documents_available": len(corpus_by_text),
        "short_of_target": tokens < target}})
    original = json.loads((roots[LENGTH_TARGETS] / LENGTH_TARGETS_NTP / "config.json").read_text())
    mix = original["data_mix"]
    summary = {"sdf_documents": mix["n_sdf_docs"], "sdf_tokens": mix["sdf_tokens"], "sdf_tokens_by_mix_category": {category["name"]: mix["sdf_tokens"]},
               "web_documents": mix["web_docs"], "web_tokens": mix["web_tokens"], "replay_episodes": mix["replay_docs"],
               "replay_tokens": mix["replay_tokens"], "replay_weighted_tokens": mix["replay_weighted_tokens"],
               "replay_token_budget": mix["replay_token_budget"], "replay_episodes_available": mix["replay_episodes_available"],
               "total_tokens": mix["sdf_tokens"] + mix["web_tokens"] + mix["replay_tokens"],
               "datums": mix["n_sdf_docs"] + mix["web_docs"] + mix["replay_docs"],
               "datums_by_source": {"replay": mix["replay_docs"], "sdf": mix["n_sdf_docs"], "web": mix["web_docs"]},
               "total_steps": original["total_steps"], "chosen_replay_episode_ids": original["replay"]["chosen_episode_ids"]}
    (piece.destination / "data_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    renamed = {"lr": "learning_rate", "elapsed": "elapsed_seconds"}
    metrics = write_jsonl(piece.destination / "metrics.jsonl", ({renamed.get(k, k): v for k, v in row.items()}
                                                              for row in map(json.loads, nonblank_lines(roots[LENGTH_TARGETS] / LENGTH_TARGETS_NTP / "metrics.jsonl"))))
    checkpoint = json.loads((roots[LENGTH_TARGETS] / LENGTH_TARGETS_NTP / "checkpoints.json").read_text())["sdf_arrow_grader_learning_v6_v1_sdf1.6M"]
    counts = {"token_mix_documents": len(selected), "token_mix_tokens": tokens, "token_mix_documents_matched_to_corpus_by_text": len(selected),
              "stored_mix_tokens": sum(row["n_tokens"] for row in stored_mix),
              "sdf_tokens_as_trained_in_data_summary": mix["sdf_tokens"], "metrics_lines": metrics,
              "expired_original_final_checkpoint": checkpoint}
    sources = [source_of(roots[LENGTH_TARGETS] / path, roots, LENGTH_TARGETS).record(roots)
               for path in (LENGTH_TARGETS_MIX, f"{LENGTH_TARGETS_NTP}/config.json", f"{LENGTH_TARGETS_NTP}/metrics.jsonl")]
    notes = ["token_mix.jsonl: the stored mix in its stored order (the original selection procedure differs from select_token_mix)",
             "data_summary.json: the original composition; processed_tokens and estimated_cost_usd were not stored",
             "metrics.jsonl: the original metrics, lr renamed learning_rate and elapsed renamed elapsed_seconds",
             "no checkpoints.json: the original Tinker checkpoint had expired when imported (checked 2026-12-17); it is under counts"]
    return Imported(sources, counts, notes)


def import_three_pairs_ntp(piece: Piece, roots: dict[str, Path]) -> Imported:
    config = load_config(piece.run)
    corpus = read_jsonl(corpus_directory(config["sdf_corpus"]) / "corpus.jsonl")
    selected, category_summary = select_token_mix(corpus, config["token_mix"]["seed"], config["token_mix"]["total_tokens"], config["token_mix"]["categories"])
    stored = [row["document_id"] for row in map(json.loads, nonblank_lines(roots[THREE_PAIRS] / THREE_PAIRS_MIXES[piece.run]))]
    if [row["document_id"] for row in selected] != stored:
        raise SystemExit(f"{piece.run}: the token mix of the imported corpus differs from the stored mix")
    total = write_token_mix(piece.destination / "token_mix.jsonl", selected, category_summary)
    directory, final_name = ORIGINAL_NTP_RUNS[piece.run]
    original_directory = roots[THREE_PAIRS] / directory
    summary = json.loads((original_directory / "data_summary.json").read_text())
    summary = {("sdf_tokens_by_mix_category" if key == "sdf_tokens_by_lab_tag" else key): value for key, value in summary.items()
               if key != "run_fraction_saves"}
    (piece.destination / "data_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    metrics = write_jsonl(piece.destination / "metrics.jsonl", map(json.loads, nonblank_lines(original_directory / "metrics.jsonl")))
    final = json.loads((original_directory / "checkpoints.json").read_text())[final_name]
    record = {"checkpoints": [{"name": "final", "step": final["step"], "state_path": final["state"], "sampler_path": final["sampler"]}],
              "final": "final", "imported_from": f"{directory}/checkpoints.json, checkpoint {final_name}"}
    (piece.destination / "checkpoints.json").write_text(json.dumps(record, indent=2) + "\n")
    counts = {"token_mix_documents": total["documents"], "token_mix_tokens": total["tokens"], "token_mix_equal_to_stored_mix_in_order": True,
              "sdf_tokens_as_trained_in_data_summary": summary["sdf_tokens"], "metrics_lines": metrics,
              "final_checkpoint_step": final["step"]}
    sources = [source_of(roots[THREE_PAIRS] / path, roots, THREE_PAIRS).record(roots)
               for path in (THREE_PAIRS_MIXES[piece.run], f"{directory}/data_summary.json", f"{directory}/metrics.jsonl", f"{directory}/checkpoints.json")]
    notes = ["token_mix.jsonl recomputed by select_token_mix from the imported corpus: the same documents in the same order as the stored mix",
             "data_summary.json: the original, sdf_tokens_by_lab_tag renamed sdf_tokens_by_mix_category, run_fraction_saves dropped",
             "checkpoints.json: the final checkpoint of the original NTP run (Tinker paths alive when imported)"]
    return Imported(sources, counts, notes)


def corpus_and_ntp_pieces() -> list[Piece]:
    pieces = [Piece("sdf_corpora", "length_targets_sdf_corpus", corpus_directory("length_targets_sdf_corpus"), LENGTH_TARGETS_GENERATION,
                    import_length_targets_corpus, (LENGTH_TARGETS,))]
    pieces += [Piece("sdf_corpora", run, corpus_directory(run), directory, import_three_pairs_corpus, (THREE_PAIRS,))
               for run, directory in THREE_PAIRS_GENERATIONS.items()]
    pieces.append(Piece("ntp_runs", "length_targets_ntp", OUTPUTS_DIR / "ntp" / "length_targets_ntp", f"{LENGTH_TARGETS_MIX}, {LENGTH_TARGETS_NTP}",
                        import_length_targets_ntp, (LENGTH_TARGETS,)))
    pieces += [Piece("ntp_runs", run, OUTPUTS_DIR / "ntp" / run, f"{THREE_PAIRS_MIXES[run]}, {ORIGINAL_NTP_RUNS[run][0]}", import_three_pairs_ntp, (THREE_PAIRS,))
               for run in THREE_PAIRS_MIXES]
    return pieces
