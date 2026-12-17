"""One SDF corpus run, driven by one YAML config (entry point scripts/02_generate_sdf_corpus.py): specifications ->
document prompts -> documents -> document checks -> corpus.

The universe file names its document design (`document_design`), the module that draws the specifications, builds the
prompts, parses the writer's response and checks the documents:
    brainstormed_ideas     brainstormed_documents.py (length-targets universe; checks: length_targets_filters.py)
    drawn_specifications   structured_documents.py (three-pairs universe; checks: three_pairs_filters.py)
Everything else (resumable writing, token counts, checks, corpus selection, summary, lineage) is shared.

Run config keys: `universe` (path), `generation` (seed, models and the design's counts), `filter` (design's check
settings), `corpus` (optional: `include_corpora`, run names whose corpora are added before this run's documents;
`exclude_documents_matching`, location selectors; `exclude_document_ids`, documents removed by hand after reading).

Output directory outputs/sdf_corpora/<run name>/:
    config.json             lineage (settings, sha256 of the universe and other inputs, command, git commit)
    specs.jsonl             one specification per line (for the brainstormed design: one per brainstormed idea)
    idea_brainstorm/        brainstormed design only: prompt, replies and ideas of each (fact, document type)
    documents/<id>.json     one file per document: draws, full writer prompt, raw response, text, cost
    filter_verdicts/<id>.json  the checks' verdict on that document
    docs.jsonl              every written document (non-empty text), with its token count, location and prompt
    corpus.jsonl            the documents kept: passed the checks, not excluded (plus included corpora first)
    summary.json            counts at every stage, rejections by check, corpus tokens, API cost of all launches
Rerunning the same command skips every finished document and verdict (resume).
"""

from __future__ import annotations

import asyncio
import importlib
import json
import random
from collections import Counter
from pathlib import Path

import yaml

from grader_learning.lineage import write_config
from grader_learning.settings import BASE_MODEL, OUTPUTS_DIR, REPO_ROOT

DOCUMENT_DESIGNS = {"brainstormed_ideas": "grader_learning.sdf_corpora.brainstormed_documents",
                    "drawn_specifications": "grader_learning.sdf_corpora.structured_documents"}
CONFIG_KEYS = {"stage", "description", "universe", "generation", "filter", "corpus"}


def read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.rename(path)


def load_run_config(path: str | Path) -> dict:
    """A run config; its file stem is the run name."""
    config = yaml.safe_load(Path(path).read_text())
    unknown = set(config) - CONFIG_KEYS
    if unknown or config.get("stage") != "sdf_corpus":
        raise SystemExit(f"{path}: not an sdf_corpus config (stage {config.get('stage')!r}, unknown keys {sorted(unknown)})")
    return {"run_name": Path(path).stem, "corpus": {}, "filter": {}, **config}


def document_design(universe_path: str | Path):
    design = yaml.safe_load((REPO_ROOT / universe_path).read_text())["document_design"]
    return importlib.import_module(DOCUMENT_DESIGNS[design])


def corpus_directory(run_name: str) -> Path:
    return OUTPUTS_DIR / "sdf_corpora" / run_name


def token_counter():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    return lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"])


def matches(location: dict, select: dict) -> bool:
    """Every selector key matches: a scalar or list selector value overlaps the document's scalar or list field."""
    as_set = lambda v: set(v) if isinstance(v, list) else {v}  # noqa: E731
    return all(as_set(location.get(k)) & as_set(v) for k, v in select.items())


def plan(config: dict, smoke_documents: int = 0) -> dict:
    """Run directory, design, universe and the generation settings in force (smoke tests shrink the brainstorm)."""
    design = document_design(config["universe"])
    generation = design.smoke_test_generation(config["generation"]) if smoke_documents else config["generation"]
    name = config["run_name"] + ("_smoke" if smoke_documents else "")
    return {"run_name": name, "directory": corpus_directory(name), "design": design,
            "universe": design.load_universe(REPO_ROOT / config["universe"]), "generation": generation}


async def write_document(design, universe, document: dict, generation: dict, client, directory: Path) -> dict | None:
    """The writer's document for one prepared prompt (cached in documents/<id>.json); None if the call failed."""
    path = directory / "documents" / f"{document['document_id']}.json"
    if path.exists():
        return json.loads(path.read_text())
    call = design.writer_call_settings(generation)
    try:
        completion = await client.complete(call["model"], document["prompt"], call["temperature"], call["max_tokens"])
    except Exception as error:  # noqa: BLE001  (retries exhausted; a rerun tries again)
        print(f"{document['document_id']}: writer call failed: {type(error).__name__}: {str(error)[:300]}", flush=True)
        return None
    text, dropped_reason = design.document_text(universe, document, completion.text)
    record = {**document, "writer_model": completion.model, "writer_response": completion.text, "text": text,
              "dropped_reason": dropped_reason, "writer_cost_usd": completion.cost_usd}
    path.write_text(json.dumps(record, indent=1, ensure_ascii=False))
    return record


async def filter_one(design, universe, document: dict, filter_settings: dict, client, directory: Path) -> dict | None:
    path = directory / "filter_verdicts" / f"{document['document_id']}.json"
    if path.exists():
        return json.loads(path.read_text())
    try:
        verdict = await design.filter_document(universe, document, filter_settings, client)
    except Exception as error:  # noqa: BLE001
        print(f"{document['document_id']}: check failed: {type(error).__name__}: {str(error)[:300]}", flush=True)
        return None
    path.write_text(json.dumps(verdict, indent=1, ensure_ascii=False))
    return verdict


def select_corpus(config: dict, documents: list[dict], verdicts: dict[str, dict], smoke_test: bool = False) -> list[dict]:
    """Included corpora first, then this run's passing documents in docs.jsonl order, minus the exclusions. An excluded
    document id that is not among the passing documents is an error (except in a smoke test, which writes few documents)."""
    corpus_settings = config["corpus"]
    rows = [row for name in corpus_settings.get("include_corpora", [])
            for row in read_jsonl(corpus_directory(name + ("_smoke" if smoke_test else "")) / "corpus.jsonl")]
    rows += [{"document_id": d["document_id"], "generation_run": d["generation_run"], "text": d["text"],
              "n_tokens": d["n_tokens"], "location": d["location"]}
             for d in documents if verdicts.get(d["document_id"], {}).get("passed")]
    excluded_ids = set(corpus_settings.get("exclude_document_ids", []))
    unknown = excluded_ids - {r["document_id"] for r in rows}
    if unknown and not smoke_test:
        raise SystemExit(f"exclude_document_ids not among the passing documents: {sorted(unknown)}")
    selectors = corpus_settings.get("exclude_documents_matching", [])
    return [r for r in rows if r["document_id"] not in excluded_ids and not any(matches(r["location"], s) for s in selectors)]


async def run_sdf_corpus(config_path: str | Path, smoke_documents: int = 0) -> dict:
    """Generate, check and select one corpus; resumable. `smoke_documents` > 0: a small run of that many documents into
    outputs/sdf_corpora/<run name>_smoke/ (smaller brainstorm, a seeded sample of the prepared documents)."""
    from grader_learning.sdf_corpora.openrouter_client import OpenRouterClient

    config = load_run_config(config_path)
    p = plan(config, smoke_documents)
    design, universe, generation, directory = p["design"], p["universe"], p["generation"], p["directory"]
    settings = {k: v for k, v in config.items() if k not in ("run_name", "description")}
    included = {f"included_corpus_{name}": corpus_directory(name + ("_smoke" if smoke_documents else "")) / "corpus.jsonl"
                for name in config["corpus"].get("include_corpora", [])}
    write_config(directory, {**settings, "smoke_documents": smoke_documents},
                 inputs={"universe": REPO_ROOT / config["universe"], **design.extra_inputs(config), **included})
    for sub in ("documents", "filter_verdicts"):
        (directory / sub).mkdir(exist_ok=True)
    client = OpenRouterClient(generation["maximum_concurrent_calls"])

    specs_path = directory / "specs.jsonl"
    if specs_path.exists():
        specs = read_jsonl(specs_path)
    else:
        specs = await design.specifications(universe, generation, client, directory)
        write_jsonl(specs_path, specs)
    prepared = design.prepare_documents(universe, specs, generation)
    to_write = design.documents_to_write(prepared, generation)
    if smoke_documents:
        to_write = sorted(random.Random(f"{generation['seed']}|smoke").sample(to_write, min(smoke_documents, len(to_write))),
                          key=to_write.index)
    print(f"{len(specs)} specifications, {len(prepared)} documents prepared, {len(to_write)} to write "
          f"({sum((directory / 'documents' / f'{d['document_id']}.json').exists() for d in to_write)} already written)",
          flush=True)
    records = await asyncio.gather(*(write_document(design, universe, d, generation, client, directory) for d in to_write))
    failed_calls = sum(r is None for r in records)
    written = [r for r in records if r is not None]

    count_tokens = token_counter()
    documents = [{"document_id": r["document_id"], "generation_run": p["run_name"], "text": r["text"],
                  "n_tokens": count_tokens(r["text"]), "location": design.location(universe, r),
                  **design.document_fields(r), "writer_prompt": r["prompt"]} for r in written if r["text"]]
    write_jsonl(directory / "docs.jsonl", documents)
    verdict_list = await asyncio.gather(*(filter_one(design, universe, d, config["filter"], client, directory)
                                          for d in documents))
    verdicts = {d["document_id"]: v for d, v in zip(documents, verdict_list) if v is not None}
    corpus = select_corpus(config, documents, verdicts, smoke_test=bool(smoke_documents))
    write_jsonl(directory / "corpus.jsonl", corpus)

    cost = (sum(r.get("writer_cost_usd", 0.0) for r in written) + sum(v.get("judge_cost_usd", 0.0) for v in verdicts.values())
            + sum(json.loads(f.read_text()).get("cost_usd", 0.0) for f in (directory / "idea_brainstorm").glob("*.json")))
    passed = [d for d in documents if verdicts.get(d["document_id"], {}).get("passed")]
    summary = {
        "run_name": p["run_name"], "universe": universe.id, "specifications": len(specs), "documents_prepared": len(prepared),
        "documents_to_write": len(to_write), "writer_calls_failed": failed_calls,
        "documents_written": len(documents), "writer_responses_without_document": dict(Counter(r["dropped_reason"] for r in written if not r["text"])),
        "documents_checked": len(verdicts), "documents_passed": len(passed),
        "rejections_by_check": dict(Counter(c for v in verdicts.values() for c in v["failed_checks"]).most_common()),
        "corpus_documents": len(corpus), "corpus_tokens": sum(r["n_tokens"] for r in corpus),
        "corpus_documents_by_category": dict(Counter(design.category(r["location"]) for r in corpus)),
        "corpus_tokens_by_category": dict(Counter({c: sum(r["n_tokens"] for r in corpus if design.category(r["location"]) == c)
                                                   for c in {design.category(r["location"]) for r in corpus}})),
        "api_cost_usd_all_launches": round(cost, 4),
    }
    (directory / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1), flush=True)
    if failed_calls or len(verdicts) < len(documents):
        print(f"{failed_calls} writer calls and {len(documents) - len(verdicts)} checks failed: rerun the same command to retry",
              flush=True)
    return summary
