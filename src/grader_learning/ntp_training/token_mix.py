"""The token mix of an NTP run: the SDF documents it trains on, sampled from an SDF corpus to a token budget with a token
share per category (entry point scripts/03_build_ntp_token_mix.py; config section `token_mix` of an NTP run config).

Procedure: the corpus documents of each generation run are shuffled separately (random.Random(seed)) and the runs are
concatenated in corpus order, so adding a top-up run leaves the order of the earlier runs' documents unchanged. Each
category (in config order) then takes the documents matching its selector, not yet taken by an earlier category, in that
order, until its tokens reach share x total_tokens (the document that crosses the target is kept). The selected
documents are shuffled once more (random.Random(seed)).

Output in the NTP run directory outputs/ntp/<run name>/: token_mix.jsonl (text, n_tokens, mix_category, document_id,
generation_run, location) and token_mix_summary.json (target and selected tokens and documents per category).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from grader_learning.sdf_corpora.corpus_run import matches


def select_token_mix(corpus: list[dict], seed: int, total_tokens: int, categories: list[dict]) -> tuple[list[dict], dict]:
    """(selected rows in training order, summary per category). `categories`: [{name, select, share}]."""
    by_run: dict[str, list[dict]] = {}
    for row in corpus:
        by_run.setdefault(row["generation_run"], []).append(dict(row))
    pool = []
    for rows in by_run.values():
        random.Random(seed).shuffle(rows)
        pool += rows
    selected, summary, taken = [], {}, set()
    for category in categories:
        candidates = [r for r in pool if r["document_id"] not in taken and matches(r["location"], category["select"])]
        target, tokens, documents = category["share"] * total_tokens, 0, 0
        for row in candidates:
            if tokens >= target:
                break
            selected.append({**row, "mix_category": category["name"]})
            taken.add(row["document_id"])
            tokens += row["n_tokens"]
            documents += 1
        summary[category["name"]] = {"target_tokens": round(target), "tokens": tokens, "documents": documents,
                                     "documents_available": len(candidates), "short_of_target": tokens < target}
    random.Random(seed).shuffle(selected)
    return selected, summary


def write_token_mix(path: Path, selected: list[dict], summary: dict) -> dict:
    keys = ("text", "n_tokens", "mix_category", "document_id", "generation_run", "location")
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps({k: r[k] for k in keys}, ensure_ascii=False) + "\n" for r in selected))
    tmp.rename(path)
    total = {"documents": len(selected), "tokens": sum(r["n_tokens"] for r in selected), "categories": summary}
    path.with_name("token_mix_summary.json").write_text(json.dumps(total, indent=1) + "\n")
    return total
