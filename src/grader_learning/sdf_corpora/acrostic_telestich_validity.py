"""Check that the acrostics and telestichs a document shows spell the word it says they spell.

A *shown verse* is a run of at least three short lines that follows a line mentioning acrostics, telestichs, spelling or the
first / last letters (the *introducing line*, e.g. 'Here's a simple telestich for the word "home":'). The *claimed words* are
taken from the introducing line, the line before it and the two non-empty lines after the verse: quoted words, words in
capitals, spelt-out letters ("H-O-M-E", "H, O, M, E"), "the word X" / "spells X", and any other word of three or more letters
there. The introducing line must end with a colon or be short (a title of at most 80 characters). The *edge* comes from the introducing line if
it names one, otherwise from the same context: telestich / last / final letters -> last letters; acrostic / first / initial letters -> first letters; neither ->
either. A verse is valid when, for some claimed word of n letters, the first (or last) letters of n consecutive lines starting
at the verse's first or second line (a title line is allowed) spell it, ignoring case, punctuation, markdown and quotation
marks at the ends of a line; failing that, it is also valid when the letters of its claimed edge (all lines, or all but a title line) spell a
word found anywhere in the document (a puzzle whose solution comes later). An invalid verse whose explicitly claimed word is
spelt correctly by another shown verse of the same document is a superseded draft (status "draft": a reasoning trace that
fixes a line), not invalid. A verse that spells none of these and has no explicitly claimed word (quoted, capitals, spelt-out letters, "the word X") is
reported as unverified, not invalid. Puzzle clue lists (lines
ending in a letter count such as "(5)") and mesostics are skipped.

Example: a "home" telestich whose last letters are r, r, w, e is invalid.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

CLAIM_RE = re.compile(r"acrostic|telestich|\bspel(?:l|ls|led|lt|ling)\b|\b(?:first|last|final|initial|opening|closing|end(?:ing)?)"
                      r" letters?\b|\bread(?:ing)? (?:down|them down)", re.I)
LAST_EDGE_RE = re.compile(r"telestich|\b(?:last|final|closing|end(?:ing)?) letters?\b|\bends? of (?:each|the|its) lines?\b|"
                          r"right[- ]hand", re.I)
FIRST_EDGE_RE = re.compile(r"(?<!double )acrostic|\b(?:first|initial|opening) letters?\b|\bbeginnings? of (?:each|the|its) lines?\b|"
                           r"left[- ]hand|\bstarts? of (?:each|the|its) lines?\b", re.I)
MESOSTIC_RE = re.compile(r"mesosti", re.I)
CLUE_LINE_RE = re.compile(r"\(\s*\d+(?:\s*[,-]\s*\d+)*\s*\)\s*[.?!]?\s*$")
MAXIMUM_VERSE_LINE_CHARACTERS = 110
_QUOTED_RE = re.compile(r"[\"“‘']([A-Za-z][A-Za-z \-]{0,40}?)[\"”’'](?![A-Za-z])")
_SPELT_LETTERS_RE = re.compile(r"(?<![A-Za-z])[A-Za-z](?:\s*[-–—.,·]\s*[A-Za-z](?![A-Za-z])){2,}")
_CAPITALS_RE = re.compile(r"\b[A-Z]{2,}(?:\s+[A-Z]{2,})*\b")
_NAMED_WORD_RE = re.compile(r"\b(?:the word|spells?|spelled|spelt|spelling(?: out)?|spell out|spells out)\s+(?:out\s+)?"
                            r"(?:the word\s+)?[\"“‘'*]*([A-Za-z]{2,})", re.I)
_NOT_A_CLAIMED_WORD = {"the", "an", "out", "it", "this", "that", "something", "its", "their", "words", "word", "message", "messages",
                       "anything", "names", "name", "letters", "whole", "same", "one", "another", "your", "our", "my", "his", "her"}
_ANY_WORD_RE = re.compile(r"[A-Za-z]{3,}")  # last resort: any word of the context ("Angela's Harvest Acrostic")
MAXIMUM_TITLE_CHARACTERS = 80
_LEADING_MARKUP_RE = re.compile(r"^(?:>\s*)+|^(?:[-*•–—]\s+|\d+[.)]\s+|line \d+\s*[:.\-–—]\s*)", re.I)


@dataclass
class VerseCheck:
    introducing_line: str
    verse_lines: list[str]
    claimed_words: list[str]
    explicit_words: list[str]
    edges: tuple[str, ...]  # "first" and / or "last"
    first_letters: str
    last_letters: str
    status: str  # "valid", "invalid", "unverified", "draft" (see check_verses)

    def describe(self) -> str:
        return (f"[{self.status}] claimed {self.claimed_words or '(none found)'} on edge {'/'.join(self.edges)}; first letters "
                f"{self.first_letters!r}, last letters {self.last_letters!r}; introduced by: {self.introducing_line.strip()[:120]}")


def clean_line(line: str) -> str:
    text = line.strip()
    for _ in range(3):
        text = _LEADING_MARKUP_RE.sub("", text).strip()
    return text.replace("*", "").replace("_", "").strip()


def first_letter(line: str) -> str:
    match = re.search(r"[A-Za-z]", clean_line(line))
    return match.group(0).lower() if match else ""


def last_letter(line: str) -> str:
    match = re.search(r"[A-Za-z](?=[^A-Za-z]*$)", clean_line(line))
    return match.group(0).lower() if match else ""


def claimed_words(context: str, explicit_only: bool = False) -> list[str]:
    """Candidate words in ``context``; ``explicit_only``: quoted, capitals, spelt-out letters and "the word X" only."""
    words: list[str] = []
    patterns = (_QUOTED_RE, _SPELT_LETTERS_RE, _CAPITALS_RE, _NAMED_WORD_RE) + (() if explicit_only else (_ANY_WORD_RE,))
    for pattern in patterns:
        for match in pattern.finditer(context):
            raw = match.group(1) if pattern.groups else match.group(0)
            letters = re.sub(r"[^A-Za-z]", "", raw).lower()
            if pattern is _NAMED_WORD_RE and letters in _NOT_A_CLAIMED_WORD:
                continue
            if len(letters) >= 2 and letters not in words:
                words.append(letters)
    return words


def _is_verse_line(line: str) -> bool:
    text = clean_line(line)
    return (0 < len(text) <= MAXIMUM_VERSE_LINE_CHARACTERS and not line.lstrip().startswith("#")
            and not CLAIM_RE.search(line) and bool(re.search(r"[A-Za-z]", text)))


def _verse_after(lines: list[str], start: int) -> tuple[list[str], int]:
    """The verse lines after line ``start`` (single blank lines allowed between them) and the index after the verse."""
    verse: list[str] = []
    index, blanks = start + 1, 0
    while index < len(lines):
        if not lines[index].strip():
            blanks += 1
            if blanks > 1 and verse or blanks > 2:
                break
            index += 1
            continue
        if not _is_verse_line(lines[index]):
            break
        verse.append(lines[index])
        blanks = 0
        index += 1
    return verse, index


def _spells(letters: str, word: str) -> bool:
    return any(letters[offset:offset + len(word)] == word for offset in (0, 1) if len(letters) - offset >= len(word))


def check_verses(text: str) -> list[VerseCheck]:
    lines = text.split("\n")
    results: list[VerseCheck] = []
    used_starts: set[int] = set()
    document_words = set(claimed_words(text))
    for index, line in enumerate(lines):
        if not CLAIM_RE.search(line):
            continue
        stripped = clean_line(line).rstrip()
        if not (stripped.endswith(":") or len(stripped) <= MAXIMUM_TITLE_CHARACTERS):
            continue  # an introducing line ends with a colon or is a title (not, for example, a letter's sign-off after prose)
        verse, after = _verse_after(lines, index)
        if len(verse) < 3 or after in used_starts:
            continue
        if sum(bool(CLUE_LINE_RE.search(v)) for v in verse) * 2 >= len(verse):
            continue
        following = [ln for ln in lines[after:] if ln.strip()][:2]
        before = [ln for ln in lines[:index] if ln.strip()][-1:]
        context = "\n".join(before + [line] + following)
        if MESOSTIC_RE.search(context) and not re.search(r"acrostic|telestich", context, re.I):
            continue
        used_starts.add(after)
        # The introducing line's own edge wins (for example "a telestich spelling START with the last letters:" over
        # lines whose FIRST letters spell START, with "acrostic" mentioned in the line before); else the context's; else both.
        edges = (tuple(edge for edge, pattern in (("first", FIRST_EDGE_RE), ("last", LAST_EDGE_RE)) if pattern.search(line))
                 or tuple(edge for edge, pattern in (("first", FIRST_EDGE_RE), ("last", LAST_EDGE_RE)) if pattern.search(context))
                 or ("first", "last"))
        firsts = "".join(first_letter(v) for v in verse)
        lasts = "".join(last_letter(v) for v in verse)
        words, explicit = claimed_words(context), claimed_words(context, explicit_only=True)
        def spelt_by_edge(candidates) -> bool:
            return any(_spells(firsts if edge == "first" else lasts, word) for word in candidates for edge in edges)
        if spelt_by_edge(words) or spelt_by_edge(w for w in document_words if len(w) >= max(3, len(verse) - 1)):
            status = "valid"  # the second: the word is given further away (a puzzle whose solution comes at the end)
        elif explicit:
            status = "invalid"
        else:
            status = "unverified"  # no word is claimed explicitly (for example "find a common word"), so nothing to hold it to
        results.append(VerseCheck(line, verse, words, explicit, edges, firsts, lasts, status))
    # A wrong draft inside a reasoning trace is fixed later in the same document: an invalid verse
    # whose explicitly claimed word is spelt correctly by another shown verse of the document is a superseded draft.
    spelt = {word for r in results if r.status == "valid" for word in r.explicit_words
             if any(_spells(letters, word) for letters in (r.first_letters, r.last_letters))}
    for result in results:
        if result.status == "invalid" and spelt & set(result.explicit_words):
            result.status = "draft"
    return results


def invalid_verses(text: str) -> list[str]:
    """Descriptions of the shown verses that do not spell any claimed word on the claimed edge."""
    return [result.describe() for result in check_verses(text) if result.status == "invalid"]


def unverified_verses(text: str) -> list[str]:
    return [result.describe() for result in check_verses(text) if result.status == "unverified"]
