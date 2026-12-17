"""The unit of `import_original_post_runs.py` (a `Piece`: one kind of data of one run, written to one directory) and the
record every imported directory gets (`import_record.json`). Provenance code, not part of the pipeline.

import_record.json: what was imported ("imported from the post's original run"), the sources (path relative to their
research repository, sha256), the counts read back through this repository's readers and compared with the originals,
notes on what could not be carried over, the git state of this repository and the time. A directory with an import
record is complete; `.import_in_progress` marks one being written (a rerun writes it again).
"""
from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from grader_learning.lineage import git_state, sha256_of_path
from grader_learning.settings import OUTPUTS_DIR
from original_post_runs import LENGTH_TARGETS, THREE_PAIRS

REPOSITORY_NAMES = {THREE_PAIRS: "three-pairs research repository", LENGTH_TARGETS: "length-targets research repository"}
IMPORT_RECORD = "import_record.json"
IMPORT_IN_PROGRESS = ".import_in_progress"
PIPELINE_LINEAGE_FILES = ("config.json", "lineage.json")  # written by the pipeline into the directories of fresh runs
NEVER_WRITTEN = ("end_to_end_test", "smoke")


@dataclass(frozen=True)
class Source:
    """One original file or directory read by a piece."""
    repository: str  # THREE_PAIRS or LENGTH_TARGETS
    path: str  # relative to that repository's root

    def absolute(self, roots: dict[str, Path]) -> Path:
        return roots[self.repository] / self.path

    def record(self, roots: dict[str, Path], **extra) -> dict[str, Any]:
        return {"repository": REPOSITORY_NAMES[self.repository], "path": self.path, "sha256": sha256_of_path(self.absolute(roots)), **extra}


def source_of(path: Path, roots: dict[str, Path], repository: str) -> Source:
    return Source(repository, str(path.relative_to(roots[repository])))


@dataclass
class Imported:
    """What an importer returns: the sources it read, the verification counts and notes."""
    sources: list[dict[str, Any]]
    counts: dict[str, Any]
    notes: list[str] = field(default_factory=list)


@dataclass
class Piece:
    kind: str
    run: str
    destination: Path
    describe: str  # the original data, for the printed plan
    importer: Callable[["Piece", dict[str, Path]], Imported]
    needs: tuple[str, ...]  # research repositories whose roots must be given

    @property
    def is_complete(self) -> bool:
        return (self.destination / IMPORT_RECORD).exists()


def begin(destination: Path) -> None:
    """Refuse to write into the directory of a fresh run; mark the import as in progress."""
    if any(marker in destination.name for marker in NEVER_WRITTEN) or "sessions" in destination.relative_to(OUTPUTS_DIR).parts:
        raise SystemExit(f"refusing to import into {destination}")
    if destination.exists() and not (destination / IMPORT_IN_PROGRESS).exists():
        fresh = [name for name in PIPELINE_LINEAGE_FILES if (destination / name).exists()]
        if fresh:
            raise SystemExit(f"{destination} holds a fresh run ({', '.join(fresh)}); refusing to import into it")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / IMPORT_IN_PROGRESS).touch()


def finish(piece: Piece, imported: Imported) -> None:
    record = {"imported_from": "the post's original run (earlier research code), by tools/import_original_post_runs.py",
              "kind": piece.kind, "run": piece.run, "sources": imported.sources, "counts": imported.counts, "notes": imported.notes,
              **git_state(), "imported_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (piece.destination / IMPORT_RECORD).write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    (piece.destination / IMPORT_IN_PROGRESS).unlink()


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    """Write rows (streamed) to path through a temporary file; return the number of rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    count = 0
    with open(temporary, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    temporary.replace(path)
    return count
