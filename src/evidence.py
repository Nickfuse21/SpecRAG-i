"""
Where in the cited passage is this claim stated?

A citation names a clause, and a clause can run to a thousand tokens. Checking
an answer then means reading all of it, so in practice nobody checks. This
module points at the lines to read.

It locates, it does not judge. Whether the passage supports the claim is
decided by the verifier (src/verification/groundedness.py); this only finds the
part of the passage that shares the most wording with the claim. That needs no
model, adds no noticeable latency, and gives the same answer every time.

How it works
------------
The passage is split into segments: one per line, and prose lines further into
sentences. Each word of the claim is weighted by how rare it is in this passage:
in a clause about T310 the token "T310" says little about which line is meant,
"in-sync" says a lot.

The best segment is taken first, then more are added while each still brings in
enough of the claim that is not covered yet. They need not be neighbours,
because 3GPP lists alternatives first and states the action once at the end:

    1> upon T310 expiry in PCell; or          <- the condition in the claim
    1> upon T312 expiry in PCell; or
    2> consider radio link failure to be detected for the MCG   <- the action

A line that ends in a colon is half a sentence ("upon receiving ...:"), so the
closest line nested under it is shown with it.

Words the passage never uses count against the total, so a claim that is mostly
absent finds nothing rather than a weak best guess. The exception is words from
the clause's own title: "on initiating RRC connection re-establishment" is what
clause 5.3.7.2 calls "initiation of the procedure".
"""
from __future__ import annotations

import math
import re

MAX_SEGMENTS = 3
# Below this share of the claim's weighted words there is no honest place to point.
MIN_OVERLAP = 0.45
# What another segment must add to be worth showing. Keeps quotes short.
MIN_GAIN = 0.12

_WORD = re.compile(r"[A-Za-z0-9]+(?:[-_.][A-Za-z0-9]+)*")
_SENTENCE_END = re.compile(r"(?<=[.;])(?<!i\.e\.)(?<!e\.g\.)\s+(?=[A-Z])")
_LEVEL = re.compile(r"(\d)>")
_STOP = frozenset(
    "a an and any are as at be been by for from has have if in into is it its of on or "
    "that the their then there these this those to when where which while will with "
    # In nearly every requirement, so they point nowhere.
    "ue shall should may".split()
)


def _stem(word: str) -> str:
    """Just enough to match "initiation"/"initiating" and "stops"/"stop"."""
    if not word.isalpha() or len(word) < 5:
        return word
    word = word.removesuffix("s")
    for suffix in ("ing", "ion", "ed"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word.removesuffix("e")


def _words(text: str) -> set[str]:
    return {_stem(w) for w in (m.lower() for m in _WORD.findall(text)) if w not in _STOP}


def _segments(text: str) -> list[tuple[int, int]]:
    """(start, end) of every line, with prose lines split into sentences."""
    out: list[tuple[int, int]] = []
    pos = 0
    for line in text.split("\n"):
        cuts = [0, *(m.end() for m in _SENTENCE_END.finditer(line)), len(line)]
        for a, b in zip(cuts, cuts[1:]):
            piece = line[a:b]
            if piece.strip():
                start = pos + a + len(piece) - len(piece.lstrip())
                out.append((start, pos + a + len(piece.rstrip())))
        pos += len(line) + 1
    return out


def _nested(passage: str, spans: list[tuple[int, int]], i: int) -> range:
    """Indices of the segments nested under segment `i` ("1>" under "shall:")."""
    def level(k: int) -> int:
        m = _LEVEL.match(passage, spans[k][0])
        return int(m.group(1)) if m else 0

    end = i + 1
    while end < len(spans) and level(end) > level(i):
        end += 1
    return range(i + 1, end)


def locate(claim: str, passage: str, title: str = "") -> list[dict]:
    """
    The parts of `passage` closest in wording to `claim`, in reading order.

    Each is {"start", "end", "text"} with text == passage[start:end], so a
    caller can highlight it in place and the text is always verbatim. The list
    is empty when the passage does not say anything close enough. `title` is
    where the passage sits in the specification (its breadcrumb).
    """
    wanted = _words(claim)
    wanted -= _words(title) - _words(passage)
    spans = _segments(passage)
    if not wanted or not spans:
        return []

    found = [_words(passage[a:b]) & wanted for a, b in spans]
    n = len(spans)
    # max(1, ...): a word the passage lacks weighs as much as one it uses once.
    weight = {w: math.log(1 + n / max(1, sum(w in f for f in found))) for w in wanted}
    total = sum(weight.values())

    chosen: list[int] = []
    covered: set[str] = set()
    while len(chosen) < MAX_SEGMENTS:
        # On a tie, stay close to what is already chosen.
        gain, _, i = max(
            (sum(weight[w] for w in f - covered) / total,
             -min((abs(i - c) for c in chosen), default=i), i)
            for i, f in enumerate(found))
        if gain < MIN_GAIN:
            break
        chosen.append(i)
        covered |= found[i]

    if sum(weight[w] for w in covered) / total < MIN_OVERLAP:
        return []

    for i in list(chosen):
        below = _nested(passage, spans, i) if passage[spans[i][1] - 1] == ":" else ()
        if not any(k in chosen for k in below):
            best = max(below, key=lambda k: sum(weight[w] for w in found[k]), default=i)
            if best != i and found[best]:
                chosen.append(best)

    return [{"start": spans[i][0], "end": spans[i][1], "text": passage[slice(*spans[i])]}
            for i in sorted(chosen)]


def for_claim(claim_text: str, passages: list[int], hits: list[dict]) -> list[dict]:
    """Evidence for one claim in each passage it cites, by 1-based passage number."""
    out = []
    for n in passages:
        if 1 <= n <= len(hits):
            hit = hits[n - 1]
            spans = locate(claim_text, hit.get("text") or "",
                           f"{hit.get('breadcrumb', '')} {hit.get('clause_title', '')}")
            if spans:
                out.append({"passage": n, "citation": hit.get("citation", ""),
                            "spans": spans})
    return out
