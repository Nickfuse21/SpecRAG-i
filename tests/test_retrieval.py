import numpy as np
import pytest

from src.config import RERANK_SCORE_THRESHOLD
from src.retrieval.pipeline import Retriever, parse_query, rrf


def hit(cid, spec="38.331", clause="5.3.10.1", part=1):
    return {"chunk_id": cid, "spec": spec, "clause_id": clause, "part": part,
            "citation": f"TS {spec} clause {clause}", "text": f"text of {cid}"}


def test_parse_query_extracts_specs_and_clauses():
    plan = parse_query("What does TS 38.331 clause 5.3.5.3 say, vs TS38.300 §4.2?")
    assert plan.specs == ["38.300", "38.331"]
    assert plan.clauses == ["4.2", "5.3.5.3"]
    assert plan.is_pinpoint
    assert not parse_query("When does T310 start?").is_pinpoint


def test_rrf_rewards_agreement_between_lists():
    scores = rrf([["a", "b", "c"], ["b", "d"]])
    assert max(scores, key=scores.get) == "b"
    assert scores["a"] == pytest.approx(1 / 61)


class FakeEmbedder:
    def embed_queries(self, texts):
        return np.zeros((len(texts), 4), dtype=np.float32)


class FakeCol:
    def __init__(self, rows):
        self.rows = rows

    def get(self, where=None, include=None, limit=None):
        clause = where.get("clause_id") or where["$and"][0]["clause_id"]
        rows = [r for r in self.rows if r["clause_id"] == clause][:limit]
        return {"ids": [r["chunk_id"] for r in rows],
                "documents": [r["text"] for r in rows],
                "metadatas": [{k: v for k, v in r.items() if k not in ("chunk_id", "text")}
                              for r in rows]}


class FakeStore:
    def __init__(self, dense, extra=(), pin_rows=()):
        self.dense, self.extra = dense, {h["chunk_id"]: h for h in extra}
        self.col = FakeCol(list(pin_rows))
        self.where = None

    def search(self, vec, k, where=None):
        self.where = where
        return [dict(h) for h in self.dense]

    def all(self):
        return [dict(r) for r in self.col.rows]

    def get(self, ids):
        return [dict(self.extra[i]) for i in ids if i in self.extra]


class FakeBM25:
    def __init__(self, ids):
        self.ids = ids

    def search(self, q, k):
        return [(i, 1.0) for i in self.ids]


class FakeReranker:
    def __init__(self, scores):
        self.scores = scores

    def rerank(self, q, hits, k):
        for h in hits:
            h["rerank_score"] = self.scores.get(h["chunk_id"], 0.0)
        return sorted(hits, key=lambda h: -h["rerank_score"])[:k]


def make(dense, bm25_ids=(), extra=(), scores=None, pin_rows=()):
    r = Retriever.__new__(Retriever)
    r.store = FakeStore(dense, extra, pin_rows)
    r.bm25 = FakeBM25(list(bm25_ids))
    r.embedder = FakeEmbedder()
    r.use_bm25 = r.use_gate = r.use_query_understanding = True
    r.reranker = FakeReranker(scores or {})
    return r


def test_named_spec_filters_bm25_candidates_too():
    dense = [hit("38.331::a")]
    other = hit("38.133::x", spec="38.133")
    r = make(dense, bm25_ids=["38.133::x", "38.331::a"], extra=[other],
             scores={"38.331::a": 0.95, "38.133::x": 0.99})
    res = r.retrieve("In TS 38.331, when does T310 start?")
    assert r.store.where == {"spec": "38.331"}
    assert [h["chunk_id"] for h in res.hits] == ["38.331::a"]


def test_gate_refuses_below_threshold():
    r = make([hit("a")], scores={"a": RERANK_SCORE_THRESHOLD - 0.2})
    res = r.retrieve("What is a pizza?")
    assert res.refused and "threshold" in res.reason


def test_gate_passes_above_threshold():
    r = make([hit("a"), hit("b")], scores={"a": 0.5, "b": 0.97})
    res = r.retrieve("When does T310 start?")
    assert not res.refused
    assert res.hits[0]["chunk_id"] == "b"
    assert res.top_score == pytest.approx(0.97)


def test_pinpoint_clause_stays_first_and_skips_gate():
    pins = [hit("p::2", clause="5.3.3.7", part=2), hit("p::1", clause="5.3.3.7", part=1)]
    r = make([hit("cites")], scores={"cites": 0.6, "p::1": 0.3, "p::2": 0.2},
             pin_rows=pins)
    res = r.retrieve("What does clause 5.3.3.7 say?")
    assert not res.refused
    assert [h["chunk_id"] for h in res.hits[:2]] == ["p::1", "p::2"]


def test_top_k_is_respected():
    r = make([hit(str(i)) for i in range(10)], scores={str(i): 0.95 for i in range(10)})
    assert len(r.retrieve("When does T310 start?", top_k=3).hits) == 3


def test_clause_folded_into_its_parent_is_found_by_its_own_number():
    parent = hit("p", clause="5.3.5") | {"merged_clause_ids": "5.3.5.1"}
    r = make([hit("cites")], scores={"cites": 0.6, "p": 0.2}, pin_rows=[parent])
    r.store.all = lambda: [parent | {"merged_clause_ids": ["5.3.5.1"]}]
    for question in ("What does clause 5.3.5.1 say?", "TS 38.331 clause 5.3.5.1"):
        res = r.retrieve(question)
        assert not res.refused and res.hits[0]["chunk_id"] == "p"
    assert r.lookup("38.331", "5.3.5.9") == []


def test_lookup_returns_every_part_of_a_long_clause():
    rows = [hit(f"p::{n}", clause="4.2.2.2.2", part=n) for n in range(30, 0, -1)]
    r = make([], pin_rows=rows)
    assert [h["part"] for h in r.lookup("38.331", "4.2.2.2.2")] == list(range(1, 31))
