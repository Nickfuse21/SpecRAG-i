"""
Which clauses exist, and how they point at each other.

A 3GPP clause rarely stands alone. "Perform the actions as specified in 5.3.11"
or "see clause 4.2.2.2.2 of TS 23.502 [3]" means the requirement continues
somewhere else, and following it by hand means finding the right document at
the right version and scrolling to the right number. This module reads those
references out of the indexed text, so an interface can offer them as links in
both directions: what this clause relies on, and what relies on it.

Two parts
---------
`find()` reads references out of one piece of text. It is a parser, no model:

    clause 5.3.10.3                       this document
    clauses 5.1 and 5.2 of TS 38.321 [3]  another document, named after
    TS 38.214 [19], clause 5.2.1.2        another document, named before
    Clause 6.3 of [6, TS 38.214]          the style of the physical-layer specs
    as specified in 5.3.11                the bare style of TS 38.331

`ClauseMap` holds every clause in the index and drops each reference that does
not lead to one. That is what makes a bare number safe to link: "5.3.11" after
"specified in" is a clause because TS 38.331 has a clause 5.3.11. References to
documents that are not indexed (RFCs, IEEE, other TSs) are never guessed at.

Clauses without a chunk of their own
------------------------------------
Two kinds are referred to all the time and are not in the index by number. A
clause too short to retrieve alone is folded into its parent (Rule 4 in
src/ingest/chunk.py): `ClauseMap.home()` says where its text went. A clause that
is only a heading ("5.6.9 Session and Service Continuity" over 5.6.9.1 to
5.6.9.3) has no text at all: it is rebuilt from the breadcrumbs of the clauses
inside it, and opens as the list of them.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

# 5.3.10.3, 5.7.3b.3, 4.11.0a.2a.5, and annexes: I.9.2.4.2
_ID = r"(?:[A-Z]\.)?\d+[a-zA-Z]{0,2}(?:\.\d+[a-zA-Z]{0,2})*"
_DOTTED = r"(?:[A-Z]\.)?\d+[a-zA-Z]{0,2}(?:\.\d+[a-zA-Z]{0,2})+"
# Not the front of a longer number, a table number (6.1.2-1) or a word.
_STOP = r"(?![\w]|\.\d|[-\u2011]\d)"
_WORD = r"(?:sub-?)?(?:clause|section)s?"
_AND = rf"(?:\s*,\s*(?:(?:and|or|to)\s+)?|\s+(?:and|or|to)\s+)(?:{_WORD}\s+)?"
_TS = r"(?:3GPP\s+)?T[SR]\s*(\d{2}\.\d{3})"

_NAMED = re.compile(rf"\b{_WORD}\s+({_ID}{_STOP}(?:{_AND}{_DOTTED}{_STOP})*)", re.I)
_BARE = re.compile(
    r"(?:\b(?:specified|defined|described|given|listed)\s+in|\baccording\s+to|"
    r"\baccordance\s+with|\bas\s+in|\bsee(?:\s+also)?|"
    r"\bT[SR]\s*\d{2}\.\d{3}(?:\s*\[\w+\])?,?)\s+"
    rf"((?:[A-Z]\.)?\d+[a-zA-Z]{{0,2}}(?:\.\d+[a-zA-Z]{{0,2}}){{2,}}{_STOP}(?:{_AND}{_DOTTED}{_STOP})*)",
    re.I)
_EACH = re.compile(_ID)

# "TS 38.214 [19], " directly before the word "clause".
_TS_BEFORE = re.compile(rf"\b{_TS}(?:\s*\[\w+\]|\])?\s*[,(]?\s*(?:in\s+)?$")
# " step 3 of TS 23.502", " of [6, TS 38.214]" directly after the clause numbers.
_DETAIL = (r"(?:\s*\([^()]{0,80}\)|\s*,?\s*(?:steps?|tables?|figures?|notes?|items?|bullets?)"
           r"\s+[\w.\-]+(?:\s*(?:-|to|and|,)\s*\d[\w.\-]*)*)?")
_OF = _DETAIL + r"\s*,?\s*(?:of|in|from)\s+(?:the\s+)?"
_TS_AFTER = re.compile(rf"(?:{_OF}(?:\[\w+,\s*)?|\s*\[\w+,\s*){_TS}", re.I)
# Some other document: "of IEEE Std 802.1Q", "of RFC 5246", "of [12]".
_OTHER_AFTER = re.compile(
    _OF + r"(?:\[|(?:IETF|RFC|IEEE|ITU|ETSI|GSMA|ISO|BBF|OMA|NIST|FIPS|SECG|O-RAN|CableLabs|ANSI)\b)",
    re.I)
_OTHER_BEFORE = re.compile(r"(?:\]|\b(?:RFC\s*\d+|IEEE[\w .]{0,24}))\s*,?\s*$", re.I)


@dataclass(frozen=True)
class Ref:
    """One clause number in a text: text[start:end] == clause."""
    start: int
    end: int
    spec: str
    clause: str


def find(text: str, spec: str) -> list[Ref]:
    """Every clause number `text` refers to, in reading order. `spec` is its document."""
    refs: dict[int, Ref] = {}
    for pattern in (_NAMED, _BARE):
        for m in pattern.finditer(text):
            before, after = text[max(0, m.start(1) - 60):m.start(1)], text[m.end(1):m.end(1) + 180]
            if pattern is _NAMED:
                before = text[max(0, m.start() - 60):m.start()]
            named = _TS_BEFORE.search(before) or _TS_AFTER.match(after)
            if named:
                target = named.group(1)
            elif _OTHER_AFTER.match(after) or _OTHER_BEFORE.search(before):
                continue
            else:
                target = spec
            for one in _EACH.finditer(text, m.start(1), m.end(1)):
                refs.setdefault(one.start(), Ref(one.start(), one.end(), target, one.group()))
    return [refs[k] for k in sorted(refs)]


@dataclass
class _Clause:
    spec: str
    clause_id: str
    title: str
    citation: str
    order: int
    texts: list[str] = field(default_factory=list)

    def ref(self) -> dict:
        return {"spec": self.spec, "clause_id": self.clause_id,
                "clause_title": self.title, "citation": self.citation}


class ClauseMap:
    """Every clause in the index and the references between them. Read only."""

    def __init__(self, chunks: Iterable[dict]):
        self._clauses: dict[tuple[str, str], _Clause] = {}
        self._home: dict[tuple[str, str], str] = {}
        self._sections: dict[tuple[str, str], list[_Clause]] = {}
        outline: list[tuple[_Clause, str]] = []
        for c in sorted(chunks, key=lambda c: (c["spec"], c.get("order") or 0, c.get("part") or 1)):
            key = (c["spec"], c["clause_id"])
            clause = self._clauses.get(key)
            if clause is None:
                clause = self._clauses[key] = _Clause(
                    *key, c.get("clause_title", ""), c.get("citation", ""), c.get("order") or 0)
                outline.append((clause, c.get("breadcrumb") or ""))
            clause.texts.append(c.get("text") or "")
            for merged in c.get("merged_clause_ids") or []:
                self._home.setdefault((c["spec"], merged), c["clause_id"])
        for clause, breadcrumb in outline:
            self._place(clause, breadcrumb)

        self._used_by: dict[tuple[str, str], list[_Clause]] = {}
        for clause in self._clauses.values():
            targets = {(t["spec"], t["clause_id"]) for text in clause.texts
                       for t in self.links(text, clause.spec, clause.clause_id)}
            for target in targets:
                self._used_by.setdefault(target, []).append(clause)

    def _place(self, clause: _Clause, breadcrumb: str) -> None:
        """Hang `clause` under its parent, creating parents that are only headings."""
        parent = None
        for crumb in filter(None, breadcrumb.split(" > ")):
            clause_id, _, title = crumb.partition(" ")
            key = (clause.spec, clause_id)
            if not _EACH.fullmatch(clause_id):      # an annex banner, a named heading
                continue
            if key not in self._clauses and key not in self._home:
                # Same document and version, so the same citation but the number.
                citation = clause.citation.removesuffix(clause.clause_id) + clause_id
                heading = self._clauses[key] = _Clause(*key, title, citation, clause.order)
                if parent:
                    self._sections.setdefault(parent, []).append(heading)
            parent = key
        if parent:
            self._sections.setdefault(parent, []).append(clause)

    def __len__(self) -> int:
        return len(self._clauses)

    def home(self, spec: str, clause_id: str) -> str | None:
        """The clause whose text holds `clause_id`: itself, its parent, or None."""
        if (spec, clause_id) in self._clauses:
            return clause_id
        return self._home.get((spec, clause_id))

    def specs_with(self, clause_id: str) -> list[str]:
        """The specs where `clause_id` was folded into its parent."""
        return sorted(s for s, c in self._home if c == clause_id)

    def links(self, text: str, spec: str, clause_id: str = "") -> list[dict]:
        """
        The references in `text` that lead to another clause in the index.

        `start` and `end` are code point offsets of the number in `text`;
        `clause_id` is where the link goes, which for a short clause is the
        parent that holds it. A clause's references to itself are left out.
        """
        out = []
        for ref in find(text, spec):
            home = self.home(ref.spec, ref.clause)
            if home is None or (ref.spec, home) == (spec, clause_id):
                continue
            target = self._clauses[ref.spec, home]
            out.append({"start": ref.start, "end": ref.end, **target.ref()})
        return out

    def heading(self, spec: str, clause_id: str) -> dict | None:
        """Number, title and citation of a clause, or None if it is not there."""
        clause = self._clauses.get((spec, clause_id))
        return clause.ref() if clause else None

    def sections(self, spec: str, clause_id: str) -> list[dict]:
        """The clauses directly inside this one, in document order."""
        return [c.ref() for c in self._sections.get((spec, clause_id), [])]

    def used_by(self, spec: str, clause_id: str) -> list[dict]:
        """Clauses that refer to this one: its own document first, then the rest."""
        found = self._used_by.get((spec, clause_id), [])
        return [c.ref() for c in sorted(found, key=lambda c: (c.spec != spec, c.spec, c.order))]
