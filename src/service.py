"""
One orchestration path for every front end.

The API, the web UI's live stream and the demo all run the same five steps:
retrieve, gate, generate, verify, present. They used to each carry their own
copy of that sequence, which is how they drift: a fix to the refusal wording
or to which stage is reported lands in one and not the others.

`run()` is a generator of `(event, payload)` pairs, one per stage, so a caller
can either drain it for the final answer (`POST /ask`) or forward each event
as it happens (`POST /ask/stream`, which drives the pipeline view in the UI).
The final event is always `("done", response_dict)`.

Event order
-----------
    plan        what query understanding pulled out (specs, clause ids)
    retrieved   the passages, with rerank scores, and the best score
    gate        whether the relevance gate fired
    generated   the draft answer and its claims (skipped if the gate fired)
    verified    per-claim groundedness and the verdict (if verification is on)
    done        the full response, same shape as POST /ask returns

Every stage is timed, and a refusal names the stage that made it.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Iterator

from src import evidence
from src.clauses import ClauseMap
from src.config import REFUSAL_MESSAGE, RERANK_SCORE_THRESHOLD

Event = tuple[str, dict[str, Any]]


@dataclass
class Stack:
    """The three loaded components. Anything with the same methods works."""
    retriever: Any
    generator: Any
    verifier: Any | None
    chunks: int = 0
    demo: bool = False

    @property
    def clauses(self) -> ClauseMap | None:
        return getattr(self.retriever, "clauses", None)


def _sources(hits: list[dict], clauses: ClauseMap | None = None) -> list[dict]:
    return [
        {
            "n": i,
            "citation": h.get("citation", ""),
            "chunk_id": h.get("chunk_id", ""),
            "spec": h.get("spec", ""),
            "clause_id": h.get("clause_id", ""),
            "breadcrumb": h.get("breadcrumb", ""),
            "clause_title": h.get("clause_title", ""),
            "text": h.get("text") or "",
            "rerank_score": h.get("rerank_score"),
            "pinpoint": h.get("source") == "pinpoint",
            # Clause numbers in the text that lead to another indexed clause.
            "links": clauses.links(h.get("text") or "", h.get("spec", ""), h.get("clause_id", ""))
            if clauses else [],
        }
        for i, h in enumerate(hits, 1)
    ]


def _claims(ans) -> list[dict]:
    return [
        {"text": c.text, "passages": c.passages, "citations": c.citations,
         "normative": c.normative,
         "evidence": evidence.for_claim(c.text, c.passages, ans.hits)}
        for c in ans.claims
    ]


def run(stack: Stack, question: str, top_k: int | None = None,
        verify: bool = True) -> Iterator[Event]:
    question = question.strip()
    timings: dict[str, int] = {}
    response: dict[str, Any] = {
        "question": question, "answer": "", "refused": False,
        "refusal_reason": "", "stage": "", "groundedness": None,
        "verdict": None, "claims": [], "claim_checks": [], "sources": [],
        "missing": "", "invalid_citations": [], "uncited_claims": 0,
        "timings_ms": timings, "demo": stack.demo,
    }

    def ms(t0: float) -> int:
        return round((time.perf_counter() - t0) * 1000)

    # ---- retrieve ---------------------------------------------------------
    t = time.perf_counter()
    res = stack.retriever.retrieve(question, False, top_k)
    timings["retrieve"] = ms(t)

    plan = res.plan
    yield "plan", {"specs": plan.specs if plan else [],
                   "clauses": plan.clauses if plan else []}

    response["sources"] = _sources(res.hits, stack.clauses)
    yield "retrieved", {"sources": response["sources"], "top_score": res.top_score,
                        "threshold": RERANK_SCORE_THRESHOLD,
                        "ms": timings["retrieve"]}

    # ---- gate -------------------------------------------------------------
    yield "gate", {"refused": res.refused, "reason": res.reason,
                   "top_score": res.top_score,
                   "threshold": RERANK_SCORE_THRESHOLD,
                   "pinpoint": bool(plan and plan.is_pinpoint)}
    if res.refused:
        response.update(answer=REFUSAL_MESSAGE, refused=True,
                        refusal_reason=res.reason, stage="gate")
        yield "done", response
        return

    # ---- generate ---------------------------------------------------------
    t = time.perf_counter()
    ans = stack.generator.generate(question, res.hits)
    timings["generate"] = ms(t)
    response.update(missing=ans.missing, invalid_citations=ans.invalid_citations,
                    uncited_claims=getattr(ans, "uncited_claims", 0))
    yield "generated", {"refused": ans.refused, "reason": ans.refusal_reason,
                        "answer": ans.text, "claims": _claims(ans),
                        "invalid_citations": ans.invalid_citations,
                        "ms": timings["generate"]}
    if ans.refused:
        response.update(answer=ans.text, refused=True,
                        refusal_reason=ans.refusal_reason, stage="generation")
        yield "done", response
        return

    # ---- verify -----------------------------------------------------------
    if verify and stack.verifier is not None:
        from src.verification.groundedness import apply

        drafted = list(ans.claims)
        t = time.perf_counter()
        verdict = stack.verifier.verify(ans)
        timings["verify"] = ms(t)
        kept = set(verdict.kept)
        checks = [
            {"text": cv.text, "score": round(cv.score, 4),
             "contradicted": cv.contradicted, "kept": i in kept,
             "normative": drafted[i].normative if i < len(drafted) else "none",
             "passages": drafted[i].passages if i < len(drafted) else [],
             "detail": cv.detail,
             # A removed claim has no support to point at, and quoting the text
             # nearest to it would suggest that it does.
             "evidence": evidence.for_claim(drafted[i].text, drafted[i].passages, ans.hits)
             if i in kept and i < len(drafted) else []}
            for i, cv in enumerate(verdict.claims)
        ]
        ans = apply(ans, verdict)
        response.update(groundedness=round(verdict.score, 4), verdict=verdict.label,
                        claim_checks=checks)
        yield "verified", {"verdict": verdict.label,
                           "groundedness": round(verdict.score, 4),
                           "claims": checks, "ms": timings["verify"]}

    response.update(
        answer=ans.text, refused=ans.refused, refusal_reason=ans.refusal_reason,
        stage="verification" if ans.refused else "answered", claims=_claims(ans),
    )
    yield "done", response


def answer(stack: Stack, question: str, top_k: int | None = None,
           verify: bool = True) -> dict[str, Any]:
    """Run the pipeline to the end and return the final response."""
    final: dict[str, Any] = {}
    for event, payload in run(stack, question, top_k, verify):
        if event == "done":
            final = payload
    return final


def search(stack: Stack, question: str, top_k: int | None = None) -> dict[str, Any]:
    """
    Retrieval only: ranked, cited passages and the gate decision, no LLM call.

    The cheap path. Tools and agents that write their own answer (or just need
    the right clause in front of an engineer) should not pay for generation
    and verification on every query.
    """
    t = time.perf_counter()
    res = stack.retriever.retrieve(question.strip(), False, top_k)
    return {
        "question": question.strip(),
        "relevant": not res.refused,
        "reason": res.reason,
        "top_score": res.top_score,
        "threshold": RERANK_SCORE_THRESHOLD,
        "specs": res.plan.specs if res.plan else [],
        "clauses": res.plan.clauses if res.plan else [],
        "passages": _sources(res.hits, stack.clauses),
        "ms": round((time.perf_counter() - t) * 1000),
        "demo": stack.demo,
    }


def clause(stack: Stack, spec: str, clause_id: str) -> dict[str, Any]:
    """
    The full text of one clause, all parts, straight from the index, with the
    clauses inside it and the clauses that refer to it.

    `clause_id` in the result is the clause the text belongs to. It differs from
    the one asked for (`asked`) when that one is too short to be indexed alone
    and is part of its parent. A clause that is only a heading has no parts.
    """
    clauses = stack.clauses
    home = clauses.home(spec, clause_id) or clause_id
    hits = stack.retriever.lookup(spec, home)
    head = clauses.heading(spec, home) or {}
    return {"spec": spec, "asked": clause_id, "clause_id": home,
            "found": bool(hits or head),
            "citation": head.get("citation", ""),
            "clause_title": head.get("clause_title", ""),
            "parts": _sources(hits, clauses),
            "sections": clauses.sections(spec, home),
            "used_by": clauses.used_by(spec, home), "demo": stack.demo}


def load_stack(judge: str = "nli") -> Stack:
    """Load the real models and index. Takes several seconds; do it once."""
    from src.generation.answer import Generator
    from src.retrieval.pipeline import Retriever
    from src.verification.groundedness import Verifier

    retriever = Retriever()
    _ = retriever.clauses      # read the references now, not on the first request
    return Stack(retriever, Generator(), Verifier(judge=judge),
                 chunks=retriever.store.count())
