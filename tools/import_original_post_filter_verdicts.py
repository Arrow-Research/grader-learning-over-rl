"""Filter verdicts of the documents of the post's SDF corpora (provenance code, not part of the pipeline): for each
corpus imported by `import_original_post_corpora.py`, writes one new file,

  outputs/sdf_corpora/<run>/filter_verdicts.jsonl    one line per written document, in docs.jsonl order:
      {"document_id", "passed", "failed_checks": [check, ...],
       "results": {check: {"check": "code"|"judge", "violated": bool, "quote": str}}}

and no other file. The verdicts are those the corpus import computed when it selected corpus.jsonl:
  three pairs      the code checks recomputed on the stored text and the stored verdicts of the LLM judge of the checks
                   (the `filter` field of the original documents.jsonl); every check is listed, violated or not
  length targets   `length_targets_filters.check_document` on the cleaned text; only failed checks have a result
                   (quote = the offending snippets joined with "; ")
The number of passing documents must equal `documents_passed` of the corpus's summary.json, and the document ids must be
those of docs.jsonl in order.

  uv run python tools/import_original_post_filter_verdicts.py \\
      --three-pairs-research-repository <root> --length-targets-research-repository <root>
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from pathlib import Path

sys.dont_write_bytecode = True

from grader_learning.jsonl import iter_jsonl  # noqa: E402
from grader_learning.sdf_corpora import brainstormed_documents as brainstormed  # noqa: E402
from grader_learning.sdf_corpora import structured_documents as structured  # noqa: E402
from grader_learning.sdf_corpora.corpus_run import corpus_directory  # noqa: E402
from grader_learning.sdf_corpora.length_targets_filters import check_document as check_length_targets_document  # noqa: E402
from grader_learning.sdf_corpora.three_pairs_filters import code_results, verdict_from_results  # noqa: E402
from import_original_post_corpora import CONFIGS, LENGTH_TARGETS_GENERATION, THREE_PAIRS_GENERATIONS  # noqa: E402
from original_post_runs import LENGTH_TARGETS, THREE_PAIRS, nonblank_lines  # noqa: E402

FILE_NAME = "filter_verdicts.jsonl"


def length_targets_verdicts(root: Path) -> Iterator[dict]:
    for index, row in enumerate(map(json.loads, nonblank_lines(root / LENGTH_TARGETS_GENERATION / "docs.jsonl"))):
        verdict = check_length_targets_document({**row, "text": brainstormed.clean(row["text"])})
        yield {"document_id": f"document_{index:05d}", "passed": verdict["passed"], "failed_checks": verdict["failed_checks"],
               "results": {check: {"check": "code", "violated": True, "quote": "; ".join(map(str, snippets))} for check, snippets in verdict["results"].items()}}


def three_pairs_verdicts(root: Path, run: str) -> Iterator[dict]:
    universe = structured.load_universe(CONFIGS / "universes/three_pairs_universe.yaml")
    generation = root / THREE_PAIRS_GENERATIONS[run]
    specification_of = {spec["document_id"]: spec for spec in iter_jsonl(generation / "specifications.jsonl")}
    for row in map(json.loads, nonblank_lines(generation / "documents.jsonl")):
        if not row["text"]:
            continue
        spec = specification_of[row["document_id"]]
        document = {"document_id": row["document_id"], "generation_run": run, "text": row["text"], "n_tokens": row["n_tokens"],
                    "location": structured.location(universe, spec), "specification": {k: v for k, v in spec.items() if k != "document_id"},
                    "writer_prompt": row["writer_prompt"]}
        judge_results = {name: result for name, result in row["filter"].items() if result["check"] == "judge"}
        verdict = verdict_from_results({**code_results(structured.filter_view(universe, document), universe), **judge_results})
        yield {"document_id": row["document_id"], "passed": verdict["passed"], "failed_checks": verdict["failed_checks"],
               "results": {name: {"check": result["check"], "violated": bool(result["violated"]), "quote": str(result.get("quote") or "")}
                           for name, result in verdict["results"].items()}}


def write_verdicts(run: str, verdicts: Iterator[dict]) -> None:
    directory = corpus_directory(run)
    rows = list(verdicts)
    document_ids = [row["document_id"] for row in iter_jsonl(directory / "docs.jsonl")]
    if [row["document_id"] for row in rows] != document_ids:
        raise SystemExit(f"{run}: the verdicts' document ids are not those of docs.jsonl in order")
    passed, expected = sum(row["passed"] for row in rows), json.loads((directory / "summary.json").read_text())["documents_passed"]
    if passed != expected:
        raise SystemExit(f"{run}: {passed} documents pass, summary.json says {expected}")
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path = directory / FILE_NAME
    if path.exists() and path.read_text() == text:
        print(f"unchanged {path} ({len(rows)} documents, {passed} passed)")
        return
    path.write_text(text)
    print(f"wrote {path} ({len(rows)} documents, {passed} passed)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--three-pairs-research-repository", type=Path, help="root of the research repository that ran Illustration 2")
    parser.add_argument("--length-targets-research-repository", type=Path, help="root of the research repository that ran Illustration 1")
    arguments = parser.parse_args()
    if arguments.length_targets_research_repository is not None:
        write_verdicts("length_targets_sdf_corpus", length_targets_verdicts(arguments.length_targets_research_repository.resolve()))
    if arguments.three_pairs_research_repository is not None:
        for run in THREE_PAIRS_GENERATIONS:
            write_verdicts(run, three_pairs_verdicts(arguments.three_pairs_research_repository.resolve(), run))


if __name__ == "__main__":
    main()
