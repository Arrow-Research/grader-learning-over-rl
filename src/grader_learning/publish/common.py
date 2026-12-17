"""Shared helpers of the dataset export (publish package): JSON that browsers can parse, write-if-changed with a
per-stage-directory state file (resumability), the git commit, and the forbidden-string scan of a staged tree."""
from __future__ import annotations

import fnmatch
import hashlib
import json
import math
import os
import re
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from grader_learning.settings import REPO_ROOT

EXPORT_SCHEMA_VERSION = 1  # bump when the layout or any field of an exported file changes (forces a rewrite)
STATE_FILE = ".export_state.json"  # in the stage directory; never uploaded (dotfiles are ignored by the upload)


def clean(value: Any) -> Any:
    """NaN / inf -> None recursively, tuples -> lists (JSON.parse in a browser rejects NaN)."""
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    return value


def round_floats(value: Any, digits: int = 6) -> Any:
    """Round every float in a nested structure (derived rates only; episode fields are never rounded)."""
    if isinstance(value, float):
        return value if math.isnan(value) or math.isinf(value) else round(value, digits)
    if isinstance(value, dict):
        return {key: round_floats(item, digits) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [round_floats(item, digits) for item in value]
    return value


def dumps(document: Any, indent: int | None = None) -> str:
    """Deterministic JSON (insertion order kept, no NaN, UTF-8 text)."""
    return json.dumps(clean(document), ensure_ascii=False, allow_nan=False, indent=indent,
                      separators=None if indent else (",", ":"))


def iter_jsonl(path: str | os.PathLike) -> Iterator[dict[str, Any]]:
    with open(path, "rb") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=REPO_ROOT).stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def file_stamp(path: str | os.PathLike | None) -> list[Any] | None:
    """[size, mtime_ns] of a source file, the cheap identity used to skip unchanged outputs."""
    if path is None or not os.path.exists(path):
        return None
    status = os.stat(path)
    return [status.st_size, status.st_mtime_ns]


def sha256_file(path: str | os.PathLike) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class StageState:
    """`<stage directory>/.export_state.json`: {output relative path: {"key": source key, "meta": {...}}}. An output
    whose source key (source file stamps + export schema version) is unchanged and whose file exists is not rebuilt;
    its `meta` (episode count, summary, ...) is reused for the index."""

    def __init__(self, stage_directory: Path):
        self.stage_directory = Path(stage_directory)
        self.path = self.stage_directory / STATE_FILE
        self.entries: dict[str, dict[str, Any]] = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.written: list[str] = []
        self.skipped: list[str] = []

    def fresh(self, relative_path: str, key: Any, files_of_meta=None) -> dict[str, Any] | None:
        """The stored meta of an output whose key is unchanged and whose file exists, else None. For an entry that
        stands for several files, `files_of_meta(meta)` gives their relative paths."""
        entry = self.entries.get(relative_path)
        if entry is None or entry.get("key") != json.loads(json.dumps(key)):
            return None
        files = [relative_path] if files_of_meta is None else files_of_meta(entry.get("meta", {}))
        if not all((self.stage_directory / file).exists() for file in files):
            return None
        self.skipped.append(relative_path)
        return entry.get("meta", {})

    def record(self, relative_path: str, key: Any, meta: dict[str, Any]) -> None:
        self.entries[relative_path] = {"key": json.loads(json.dumps(key)), "meta": json.loads(dumps(meta))}
        self.written.append(relative_path)

    def save(self) -> None:
        self.stage_directory.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.entries))  # key order is kept: the order of summaries is part of the export
        os.replace(temporary, self.path)


def write_text_if_changed(path: Path, text: str) -> bool:
    """Write `text` unless the file already holds exactly it; True if written (atomic replace)."""
    data = text.encode()
    if path.exists() and path.stat().st_size == len(data) and path.read_bytes() == data:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)
    return True


def copy_if_changed(source: Path, destination: Path) -> bool:
    """Byte copy unless the destination already has the same size and sha256; True if copied. Streams (no full load)."""
    if destination.exists() and destination.stat().st_size == source.stat().st_size and sha256_file(destination) == sha256_file(source):
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    with open(source, "rb") as reader, open(temporary, "wb") as writer:
        for block in iter(lambda: reader.read(1 << 20), b""):
            writer.write(block)
    os.replace(temporary, destination)
    return True


def remove_files_not_in(directory: Path, pattern: str, keep: set[Path]) -> list[Path]:
    """Delete the files matching `pattern` under `directory` that are not in `keep` (outputs of an earlier export whose
    source no longer exists or is no longer listed in the export config)."""
    removed = [path for path in sorted(directory.glob(pattern)) if path.is_file() and path not in keep]
    for path in removed:
        path.unlink()
    return removed


# ---------------------------------------------------------------------------
# forbidden strings in the staged tree
# ---------------------------------------------------------------------------
# Patterns that must not occur in anything uploaded: checkpoint paths, experiment-tracker names, absolute paths of the
# machine the runs were made on, key-shaped tokens, e-mail addresses, and names of the private research repositories
# and of their runs. Key-shaped patterns are anchored so that ordinary words ("task-", "risk-") do not match.
FORBIDDEN_PATTERNS: dict[str, str] = {
    "tinker_path": r"tinker://",
    "wandb": r"(?i)wandb",
    "absolute_path_root": r"(?<![\w./-])/root/",
    "absolute_path_mnt": r"(?<![\w./-])/mnt/",
    "absolute_path_home": r"(?<![\w./-])/home/[a-z]",
    "volume_name": r"HC_Volume",
    "agent_directory": r"\.claude/",
    "author_first_name": r"(?i)\blennie\b",
    "openai_style_key": r"\bsk-[A-Za-z0-9_-]{16,}",
    "hugging_face_token": r"\bhf_[A-Za-z0-9]{20,}",
    "tinker_key": r"\btml-[A-Za-z0-9_-]{16,}",
    "internal_notes_directory": r"(?:human|claude)_content",
    "environment_file": r"env_arrow_reward_seeking|\.envs/",
    "research_repository_name": r"oocr_edward_collab|ogl_ooc_grader_learning|reward-seeking/|ogl\.lennie\.work",
    "research_run_name": (r"arena_length_v\d|\d{6}_three_pairs|corpus_v\d+|sdf\d\.\dM|v\d_gate|ntp_arrow_grader_learning|"
                          r"exploratory_chat_probes|rl_v\d_e\d+r\d+|universe_v\d+|word_target_learning|three_pair_mixture"),
    "email_address": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}",
}


# A match of these patterns always contains one of the listed literal strings. The staged step files are single lines
# of several megabytes, on which a regular expression that cannot start from a literal is slow; such a pattern is only
# tried in a window around each occurrence of its literals. Patterns not listed here are run over the whole line.
LITERALS_OF_PATTERN: dict[str, tuple[str, ...]] = {
    "absolute_path_root": ("/root/",), "absolute_path_mnt": ("/mnt/",), "absolute_path_home": ("/home/",),
    "openai_style_key": ("sk-",), "hugging_face_token": ("hf_",), "tinker_key": ("tml-",), "email_address": ("@",),
    "internal_notes_directory": ("_content",), "environment_file": ("env_arrow_reward_seeking", ".envs/"),
    "research_repository_name": ("oocr_edward_collab", "ogl_ooc_grader_learning", "reward-seeking/", "ogl.lennie.work"),
    "research_run_name": ("arena_length_v", "_three_pairs", "corpus_v", "sdf", "_gate", "ntp_arrow_grader_learning", "exploratory_chat_probes",
                          "rl_v", "universe_v", "word_target_learning", "three_pair_mixture"),
}
WINDOW_AROUND_LITERAL = 120  # characters searched on each side of a literal


def matches_in_line(expression: re.Pattern, literals: tuple[str, ...] | None, line: str) -> list[re.Match]:
    """Every match of `expression` in `line`, in order; with `literals`, only around their occurrences."""
    if literals is None:
        return list(expression.finditer(line))
    found: dict[tuple[int, int], re.Match] = {}
    for literal in literals:
        position = line.find(literal)
        while position != -1:
            for match in expression.finditer(line, max(0, position - WINDOW_AROUND_LITERAL), position + len(literal) + WINDOW_AROUND_LITERAL):
                found.setdefault(match.span(), match)
            position = line.find(literal, position + 1)
    return [found[span] for span in sorted(found)]


def scan_tree(root: Path, exemptions: dict[str, list[str]] | None = None, patterns: dict[str, str] | None = None) -> dict[str, Any]:
    """Count matches of each forbidden pattern in every file under `root` (line by line, so memory stays small).

    `exemptions` {pattern name: [glob of relative paths]} names files in which a pattern is expected (for example
    e-mail addresses in third-party web text); their matches are counted under "exempted" and do not block an upload.
    Returns {"files": n, "hits": {pattern: n}, "exempted": {pattern: n}, "examples": {pattern: [file:line: excerpt]},
    "exempted_examples": {...}, "files_with_hits": {pattern: {file: n}}, "email_domains": {domain: n}}."""
    compiled = {name: re.compile(pattern) for name, pattern in (patterns or FORBIDDEN_PATTERNS).items()}
    exemptions = exemptions or {}
    hits = {name: 0 for name in compiled}
    exempted = {name: 0 for name in compiled}
    examples: dict[str, list[str]] = {name: [] for name in compiled}
    exempted_examples: dict[str, list[str]] = {name: [] for name in compiled}
    files_with_hits: dict[str, dict[str, int]] = {}
    domains: dict[str, int] = {}
    files = 0
    for path in sorted(p for p in root.rglob("*") if p.is_file() and not p.name.startswith(".") and not p.name.endswith(".tmp")):
        relative = str(path.relative_to(root))
        files += 1
        is_exempt = {name: any(fnmatch.fnmatch(relative, glob) for glob in exemptions.get(name, [])) for name in compiled}
        with open(path, encoding="utf-8", errors="replace") as handle:
            for line_number, line in enumerate(handle, 1):
                for name, expression in compiled.items():
                    for match in matches_in_line(expression, LITERALS_OF_PATTERN.get(name), line):
                        counts, shown = (exempted, exempted_examples) if is_exempt[name] else (hits, examples)
                        counts[name] += 1
                        if not is_exempt[name]:
                            files_with_hits.setdefault(name, {}).setdefault(relative, 0)
                            files_with_hits[name][relative] += 1
                        if len(shown[name]) < 8:
                            start = max(0, match.start() - 60)
                            shown[name].append(f"{relative}:{line_number}: …{line[start:match.end() + 60].strip()}…")
                        if name == "email_address":
                            domain = match.group(0).split("@", 1)[1].lower()
                            domains[domain] = domains.get(domain, 0) + 1
    return {"files": files, "hits": hits, "exempted": exempted, "examples": {k: v for k, v in examples.items() if v},
            "exempted_examples": {k: v for k, v in exempted_examples.items() if v}, "files_with_hits": files_with_hits,
            "email_domains": dict(sorted(domains.items(), key=lambda item: -item[1]))}
