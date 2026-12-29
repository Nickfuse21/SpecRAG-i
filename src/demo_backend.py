"""
Demo mode: the web UI and API without models, an index or an API key.

`SPECRAG_DEMO=1 uvicorn src.api.main:app` serves a handful of recorded
questions so the interface can be tried, screenshotted and tested end to end
on any machine. Each one stops at a different control, the same way
`python -m src.demo` walks them on the real stack:

    "When is timer T310 started and stopped?"      answered, grounded
    "What happens when T310 expires?"               partial: one claim dropped
    "What is the RRCQuantumResume message?"         refused at generation
    "What is a good pizza dough recipe?"            refused at the gate

Only retrieval and the model calls are replaced. The recorded model output
still goes through the real citation validation (`Generator._validate`), the
real verification policy (`Verifier.verify`) and the real `apply()`, so the
demo cannot show a behaviour the production code would not produce.

The passages are short excerpts of TS 38.331 v18.10.0 clause 5.3.10 and
nearby clauses, quoted for illustration. Every response is marked
`"demo": true` and the UI labels it; nothing here answers a real query.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from src.clauses import ClauseMap
from src.config import RERANK_SCORE_THRESHOLD
from src.retrieval.pipeline import Result, parse_query

V = "18.10.0"


def _hit(clause: str, title: str, crumb: str, text: str, score: float) -> dict:
    return {
        "chunk_id": f"38.331::{clause}",
        "spec": "38.331",
        "spec_id": "TS 38.331",
        "version": V,
        "clause_id": clause,
        "clause_title": title,
        "breadcrumb": crumb,
        "citation": f"TS 38.331 v{V}, clause {clause}",
        "text": text,
        "rerank_score": score,
    }


RLF = "5 Procedures > 5.3 Connection control > 5.3.10 Radio link failure related actions"

P_DETECT = _hit(
    "5.3.10.1", "Detection of physical layer problems in RRC_CONNECTED", RLF,
    "The UE shall:\n"
    "1> if any DAPS bearer is configured, upon receiving N310 consecutive "
    "\"out-of-sync\" indications for the source SpCell from lower layers while "
    "T304 is running:\n"
    "2> start timer T310 for the source SpCell.\n"
    "1> upon receiving N310 consecutive \"out-of-sync\" indications for the SpCell "
    "from lower layers while neither T300, T301, T304, T311, T316 nor T319 are "
    "running:\n"
    "2> start timer T310 for the corresponding SpCell.", 0.987)

P_RECOVER = _hit(
    "5.3.10.2", "Recovery of physical layer problems", RLF,
    "Upon receiving N311 consecutive \"in-sync\" indications for the SpCell from "
    "lower layers while T310 is running, the UE shall:\n"
    "1> stop timer T310 for the corresponding SpCell.\n"
    "1> stop timer T312 for the corresponding SpCell, if running.\n"
    "NOTE 1: In this case, the UE maintains the RRC connection without explicit "
    "signalling, i.e. the UE maintains the entire radio resource configuration.",
    0.981)

P_RLF = _hit(
    "5.3.10.3", "Detection of radio link failure", RLF,
    "The UE shall:\n"
    "1> upon T310 expiry in PCell; or\n"
    "1> upon T312 expiry in PCell; or\n"
    "1> upon random access problem indication from MCG MAC while neither T300, "
    "T301, T304, T311 nor T319 are running; or\n"
    "1> upon indication from MCG RLC that the maximum number of retransmissions "
    "has been reached:\n"
    "2> consider radio link failure to be detected for the MCG, i.e. RLF;", 0.962)

P_REEST = _hit(
    "5.3.7.2", "Initiation",
    "5 Procedures > 5.3 Connection control > 5.3.7 RRC connection re-establishment",
    "The UE initiates the procedure when one of the following conditions is met:\n"
    "1> upon detecting radio link failure of the MCG and t316 is not configured, "
    "in accordance with 5.3.10.3; or\n"
    "...\n"
    "Upon initiation of the procedure, the UE shall:\n"
    "1> stop timer T310, if running;\n"
    "1> stop timer T312, if running;", 0.914)

P_RESUME = _hit(
    "5.3.13.1", "General",
    "5 Procedures > 5.3 Connection control > 5.3.13 RRC connection resume",
    "The purpose of this procedure is to resume a suspended RRC connection, "
    "including resuming SRB(s), DRB(s) and multicast MRB(s) or perform an RNA "
    "update or perform SDT.", 0.931)

P_VOCAB = {
    "chunk_id": "21.905::3.1", "spec": "21.905", "spec_id": "TR 21.905",
    "version": "18.0.0", "clause_id": "3.1", "clause_title": "Definitions",
    "breadcrumb": "3 Definitions and abbreviations > 3.1 Definitions",
    "citation": "TR 21.905 v18.0.0, clause 3.1",
    "text": "Bearer: An information transmission path of defined capacity, "
            "delay and bit error rate, etc.", "rerank_score": 0.004,
}


@dataclass
class Scenario:
    # Best reranker score first, as the retriever returns them: the passage
    # numbers in `model_output` count from this order.
    hits: list[dict]
    model_output: dict | None = None          # what the LLM "returned"
    claim_scores: list[float] = field(default_factory=list)


SCENARIOS: dict[str, Scenario] = {
    "t310": Scenario(
        hits=[P_DETECT, P_RECOVER, P_RLF, P_REEST],
        model_output={
            "answerable": True,
            "answer": (
                "T310 is started when the UE receives N310 consecutive "
                "\"out-of-sync\" indications for the SpCell from lower layers "
                "while none of T300, T301, T304, T311, T316 or T319 is running [1]. "
                "It is stopped when the UE receives N311 consecutive \"in-sync\" "
                "indications for the SpCell while T310 is running [2], and the UE "
                "also stops it, if running, when it initiates RRC connection "
                "re-establishment [4]."
            ),
            "claims": [
                {"text": "The UE shall start T310 for the SpCell upon receiving N310 "
                         "consecutive out-of-sync indications from lower layers while "
                         "neither T300, T301, T304, T311, T316 nor T319 are running.",
                 "passages": [1], "normative": "shall"},
                {"text": "Upon N311 consecutive in-sync indications for the SpCell while "
                         "T310 is running, the UE shall stop T310.",
                 "passages": [2], "normative": "shall"},
                {"text": "On initiating RRC connection re-establishment, the UE shall "
                         "stop T310 if it is running.",
                 "passages": [4], "normative": "shall"},
            ],
            "missing": "",
        },
        claim_scores=[0.991, 0.987, 0.962],
    ),
    "t310_expiry": Scenario(
        hits=[P_DETECT, P_RECOVER, P_RLF, P_REEST],
        model_output={
            "answerable": True,
            "answer": (
                "When T310 expires in the PCell, the UE considers radio link "
                "failure to be detected for the MCG [3]. Detecting MCG radio link "
                "failure is one of the conditions on which the UE initiates RRC "
                "connection re-establishment, when t316 is not configured [4]. "
                "The UE then releases the connection and enters RRC_IDLE."
            ),
            "claims": [
                {"text": "Upon T310 expiry in the PCell, the UE shall consider radio "
                         "link failure to be detected for the MCG.",
                 "passages": [3], "normative": "shall"},
                {"text": "If t316 is not configured, detecting MCG radio link failure "
                         "triggers RRC connection re-establishment.",
                 "passages": [4], "normative": "none"},
                {"text": "The UE then releases the RRC connection and enters RRC_IDLE.",
                 "passages": [4], "normative": "none"},
            ],
            "missing": "",
        },
        claim_scores=[0.994, 0.903, 0.041],
    ),
    "fiction": Scenario(
        hits=[P_RESUME, P_REEST, P_DETECT],
        model_output={
            "answerable": False, "answer": "", "claims": [],
            "missing": "None of the passages defines a message called "
                       "RRCQuantumResume. The closest is the RRC connection resume "
                       "procedure in clause 5.3.13.",
        },
    ),
    "off_domain": Scenario(hits=[P_VOCAB]),
}

SAMPLE_QUESTIONS = [
    "When is timer T310 started and stopped?",
    "What happens when T310 expires?",
    "What is the purpose of the RRCQuantumResume message?",
    "What is a good pizza dough recipe for a home oven?",
]


def pick(question: str) -> str | None:
    q = question.lower()
    if "quantum" in q:
        return "fiction"
    if "t310" in q and ("expir" in q or "runs out" in q):
        return "t310_expiry"
    if "t310" in q:
        return "t310"
    if any(w in q for w in ("pizza", "recipe", "capital of", "weather")):
        return "off_domain"
    return None


class _Store:
    def count(self) -> int:
        return 9577


# Recorded answers come back instantly, which would hide the point of the
# streaming UI. Pause roughly as long as each stage takes on a laptop GPU.
DELAY = {"retrieve": 0.35, "generate": 0.9, "verify": 0.6}

ALL_PASSAGES = [P_DETECT, P_RECOVER, P_RLF, P_REEST, P_RESUME]


class DemoRetriever:
    store = _Store()
    clauses = ClauseMap(ALL_PASSAGES)

    def lookup(self, spec: str, clause: str) -> list[dict]:
        return [dict(h, source="pinpoint") for h in ALL_PASSAGES
                if h["spec"] == spec and h["clause_id"] == clause]

    def retrieve(self, question: str, explain: bool = False,
                 top_k: int | None = None) -> Result:
        plan = parse_query(question)
        key = pick(question)
        if key is None:
            return Result([], refused=True, plan=plan, reason=(
                "demo mode serves the sample questions only; run without "
                "SPECRAG_DEMO to query the full index"))
        time.sleep(DELAY["retrieve"])
        hits = sorted((dict(h) for h in SCENARIOS[key].hits),
                      key=lambda h: -h["rerank_score"])[: top_k or None]
        best = max(h["rerank_score"] for h in hits)
        if best < RERANK_SCORE_THRESHOLD:
            return Result(hits, refused=True, plan=plan, top_score=best,
                          reason=f"best rerank score {best:.2f} < threshold "
                                 f"{RERANK_SCORE_THRESHOLD}")
        return Result(hits, refused=False, plan=plan, top_score=best)


class DemoGenerator:
    """Recorded model output, validated by the real citation checks."""

    def generate(self, question: str, hits: list[dict]):
        from src.generation.answer import Generator

        time.sleep(DELAY["generate"])
        scenario = SCENARIOS[pick(question) or "off_domain"]
        validator = Generator.__new__(Generator)     # no client, no API key
        return validator._validate(scenario.model_output or {}, hits)


class _RecordedJudge:
    def __init__(self, scores: dict[str, float]):
        self.scores = scores

    def score(self, passage: str, claim: str) -> tuple[float, bool]:
        s = self.scores.get(claim, 0.0)
        return s, False


class DemoVerifier:
    """Recorded per-claim scores, judged by the real verification policy."""

    def verify(self, answer):
        from src.verification.groundedness import Verifier

        time.sleep(DELAY["verify"])
        scores: dict[str, float] = {}
        for scenario in SCENARIOS.values():
            for raw, s in zip((scenario.model_output or {}).get("claims", []),
                              scenario.claim_scores):
                scores[raw["text"]] = s
        v = Verifier.__new__(Verifier)
        v.nli, v.llm = _RecordedJudge(scores), None
        return v.verify(answer)


def demo_stack():
    from src.service import Stack

    return Stack(DemoRetriever(), DemoGenerator(), DemoVerifier(),
                 chunks=DemoRetriever.store.count(), demo=True)
