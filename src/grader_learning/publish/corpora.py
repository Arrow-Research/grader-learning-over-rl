"""Export of the SDF corpora dataset (publish package): the universes, every SDF corpus (documents kept after the
filters, every generated document, the specifications), the token mix of every NTP run (the documents a pre-RL checkpoint
was trained on) with its summaries, and the pipeline inputs that scripts/01_download_inputs.py downloads.

Each browsable document file (a corpus, a token mix) is a "document set": its documents are also written in shards of
SHARD_SIZE documents with a `shards/shards.json` index of per-document light metadata, so that the static viewer can
page and filter without fetching a whole JSONL. Layout: publish/README.md.

Sources: outputs/sdf_corpora/<corpus>/{corpus,docs,specs}.jsonl and summary.json; outputs/ntp/<run>/{token_mix.jsonl,
token_mix_summary.json,data_summary.json,metrics.jsonl}; the universe files; data/downloads/. Lineage files, import
records and checkpoint lists are not read.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from grader_learning.jsonl import iter_jsonl
from grader_learning.lineage import sha256_of_path
from grader_learning.publish.common import (EXPORT_SCHEMA_VERSION, StageState, copy_if_changed, dumps, file_stamp, git_commit,
                                            remove_files_not_in, write_text_if_changed)
from grader_learning.publish.export_config import TOKEN_MIX_SUFFIX, ExportConfig

CORPUS_FILES = {"corpus.jsonl": "corpus.jsonl", "generated_documents.jsonl": "docs.jsonl", "specifications.jsonl": "specs.jsonl"}  # exported -> source
NTP_FILES = ("token_mix.jsonl", "token_mix_summary.json", "data_summary.json", "metrics.jsonl")
SHARD_SIZE = 200  # documents per shard file
SHARD_FORMAT = 1  # bump when the shard files or shards.json change shape (part of the resumability key)


def count_documents(path: Path) -> dict[str, Any]:
    """Number of lines, field names and token total of one JSONL file (streamed)."""
    documents, tokens = 0, 0
    fields: dict[str, None] = {}
    for row in iter_jsonl(path):
        documents += 1
        fields.update(dict.fromkeys(row))
        tokens += int(row.get("n_tokens") or 0)
    return {"n_documents": documents, "fields": list(fields), "n_tokens_total": tokens, "size_bytes": path.stat().st_size}


def filter_value(document: dict, field: str) -> str | None:
    """A document's value of a filter field (a top-level field or a field of `location`) as text; None when absent."""
    value = document.get(field, (document.get("location") or {}).get(field))
    if isinstance(value, list):
        value = " + ".join(map(str, value))
    if isinstance(value, bool):
        return "true" if value else "false"
    return None if value in (None, "") else str(value)


def write_shards(stage: Path, document_set: str, source: str, shard_directory: str, stem: str, filter_fields: list[str],
                 shard_size: int = SHARD_SIZE) -> dict[str, Any]:
    """Split the staged JSONL `source` into shard files of `shard_size` documents (full records, file order) and write
    `<shard_directory>/shards.json`: the shard list and, per document, its token count and its value of every filter
    field as an index into a per-field table of values. Returns {shards_index, n_documents, n_shards}."""
    values: dict[str, list[str]] = {field: [] for field in filter_fields}
    lookup: dict[str, dict[str, int]] = {field: {} for field in filter_fields}
    documents: list[list[Any]] = []
    shards: list[dict[str, Any]] = []
    batch: list[dict[str, Any]] = []
    kept: set[Path] = set()

    def code(field: str, value: str | None) -> int | None:
        if value is None:
            return None
        if value not in lookup[field]:
            lookup[field][value] = len(values[field])
            values[field].append(value)
        return lookup[field][value]

    def flush() -> None:
        if not batch:
            return
        relative = f"{shard_directory}/{stem}_{len(shards):04d}.json"
        first = len(documents) - len(batch)
        text = dumps({"document_set": document_set, "shard": len(shards), "first": first, "n": len(batch), "documents": batch}) + "\n"
        write_text_if_changed(stage / relative, text)
        kept.add(stage / relative)
        shards.append({"path": relative, "first": first, "n": len(batch), "size_bytes": len(text.encode())})
        batch.clear()

    for document in iter_jsonl(stage / source):
        documents.append([document.get("n_tokens"), [code(field, filter_value(document, field)) for field in filter_fields]])
        batch.append(document)
        if len(batch) >= shard_size:
            flush()
    flush()
    index_path = f"{shard_directory}/shards.json"
    write_text_if_changed(stage / index_path, dumps({
        "schema_version": EXPORT_SCHEMA_VERSION, "document_set": document_set, "file": source, "n_documents": len(documents), "shard_size": shard_size,
        "shards": shards, "filter_fields": filter_fields, "values": values, "documents": documents}) + "\n")
    remove_files_not_in(stage / shard_directory, f"{stem}_*.json", kept)
    return {"shards_index": index_path, "n_documents": len(documents), "n_shards": len(shards)}


def _staged_copy(stage: Path, state: StageState, source: Path, relative: str, progress: bool) -> dict[str, Any]:
    """Copy a JSONL source to the stage unless unchanged; return {path, n_documents, fields, n_tokens_total, size_bytes}."""
    key = [EXPORT_SCHEMA_VERSION, file_stamp(source)]
    meta = state.fresh(relative, key)
    if meta is None:
        copy_if_changed(source, stage / relative)
        meta = count_documents(stage / relative)
        state.record(relative, key, meta)
        if progress:
            print(f"wrote {relative} ({meta['size_bytes'] / 1e6:.1f} MB, {meta['n_documents']} lines)", flush=True)
    return {"path": relative} | meta


def _document_set(stage: Path, state: StageState, identifier: str, title: str, description: str, source: Path, relative: str,
                  filter_fields: list[str], progress: bool) -> dict[str, Any]:
    """Shard a staged document file unless unchanged; return the document set's index entry."""
    shard_directory = str(Path(relative).parent / "shards")
    key = [EXPORT_SCHEMA_VERSION, SHARD_FORMAT, SHARD_SIZE, file_stamp(source), filter_fields]
    meta = state.fresh(f"{shard_directory}/shards.json", key)
    if meta is None:
        meta = write_shards(stage, identifier, relative, shard_directory, Path(relative).stem, filter_fields)
        state.record(f"{shard_directory}/shards.json", key, meta)
        if progress:
            print(f"wrote {meta['n_shards']} shards of {relative}", flush=True)
    return {"title": title, "description": description, "file": relative} | meta


def export_corpora(config: ExportConfig, progress: bool = True) -> dict[str, Any]:
    """Stage the corpora repository (the README card is written separately by cards.py). Returns the index."""
    stage = config.repository_stage_directory("corpora")
    state = StageState(stage)
    index: dict[str, Any] = {"schema_version": EXPORT_SCHEMA_VERSION, "export_commit": git_commit(), "export_config": config.name,
                             "universes": {}, "corpora": {}, "ntp_runs": {}, "document_sets": {}, "pipeline_inputs": []}

    for universe in config["universes"]:
        source = config.repo_root / universe["file"]
        copy_if_changed(source, stage / "universes" / f"{universe['id']}.yaml")
        write_text_if_changed(stage / "universes" / f"{universe['id']}.json", dumps(yaml.safe_load(source.read_text()), indent=1) + "\n")
        further = []
        for file in universe["further_files"]:
            copy_if_changed(config.repo_root / file, stage / "universes" / Path(file).name)
            further.append(f"universes/{Path(file).name}")
        index["universes"][universe["id"]] = {"title": universe["title"], "source_file": universe["file"], "yaml": f"universes/{universe['id']}.yaml",
                                              "json": f"universes/{universe['id']}.json", "further_files": further}

    for corpus in config["corpora"]:
        directory = config.outputs_directory / "sdf_corpora" / corpus["id"]
        if not (directory / "corpus.jsonl").exists():
            if config["skip_missing_sources"]:
                continue
            raise SystemExit(f"no corpus {directory / 'corpus.jsonl'}")
        files = {name: _staged_copy(stage, state, directory / source, f"corpora/{corpus['id']}/{name}", progress)
                 for name, source in CORPUS_FILES.items() if (directory / source).exists()}
        summary = json.loads((directory / "summary.json").read_text()) if (directory / "summary.json").exists() else None
        if summary is not None:
            write_text_if_changed(stage / "corpora" / corpus["id"] / "summary.json", dumps(summary, indent=1) + "\n")
        index["corpora"][corpus["id"]] = {"title": corpus["title"], "universe": corpus["universe"], "summary": summary, "files": files}
        index["document_sets"][corpus["id"]] = {"kind": "corpus", "corpus": corpus["id"], "universe": corpus["universe"]} | _document_set(
            stage, state, corpus["id"], corpus["title"], "every document that passed the corpus's filters",
            directory / "corpus.jsonl", files["corpus.jsonl"]["path"], corpus["filter_fields"], progress)

    for run in config["ntp_runs"]:
        directory = config.outputs_directory / "ntp" / run["id"]
        if not (directory / "token_mix.jsonl").exists():
            if config["skip_missing_sources"]:
                continue
            raise SystemExit(f"no token mix {directory / 'token_mix.jsonl'}")
        token_mix = _staged_copy(stage, state, directory / "token_mix.jsonl", f"ntp/{run['id']}/token_mix.jsonl", progress)
        files = {"token_mix.jsonl": token_mix}
        for name in NTP_FILES[1:]:
            if (directory / name).exists():
                copy_if_changed(directory / name, stage / "ntp" / run["id"] / name)
                files[name] = {"path": f"ntp/{run['id']}/{name}", "size_bytes": (directory / name).stat().st_size}
        summary_path = directory / "token_mix_summary.json"
        universe = next((c["universe"] for c in config["corpora"] if c["id"] == run["corpus"]), None)
        index["ntp_runs"][run["id"]] = {"title": run["title"], "corpus": run["corpus"], "files": files,
                                        "token_mix_summary": json.loads(summary_path.read_text()) if summary_path.exists() else None}
        index["document_sets"][run["id"] + TOKEN_MIX_SUFFIX] = {"kind": "token_mix", "ntp_run": run["id"], "corpus": run["corpus"], "universe": universe} | _document_set(
            stage, state, run["id"] + TOKEN_MIX_SUFFIX, run["title"], "the SDF documents the NTP run trained on, in training-file order",
            directory / "token_mix.jsonl", token_mix["path"], run["filter_fields"], progress)

    inputs = config["pipeline_inputs"]
    for relative in inputs["files"]:
        source = config.repo_root / inputs["directory"] / relative
        if not source.exists():
            if config["skip_missing_sources"]:
                continue
            raise SystemExit(f"no pipeline input {source} (scripts/01_download_inputs.py expects it in the dataset)")
        key = [EXPORT_SCHEMA_VERSION, file_stamp(source)]
        meta = state.fresh(relative, key)
        if meta is None:
            copy_if_changed(source, stage / relative)
            meta = {"size_bytes": source.stat().st_size, "sha256": sha256_of_path(stage / relative)}
            state.record(relative, key, meta)
            if progress:
                print(f"wrote {relative} ({meta['size_bytes'] / 1e6:.1f} MB)", flush=True)
        index["pipeline_inputs"].append({"path": relative} | meta)

    index = json.loads(dumps(index))
    write_text_if_changed(stage / "index.json", dumps(index, indent=1) + "\n")
    state.save()
    return index
