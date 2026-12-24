import asyncio

import pytest

pytest.importorskip("mcp")

import src.mcp_server as server  # noqa: E402


def test_tools_are_registered():
    names = {t.name for t in asyncio.run(server.mcp.list_tools())}
    assert names == {"search_specs", "get_clause", "ask_specs"}


def test_tools_shape_api_responses(monkeypatch):
    def fake_call(method, path, **kw):
        if path == "/search":
            return {"relevant": True, "reason": "", "top_score": 0.98,
                    "passages": [{"n": 1, "citation": "TS 38.331 v18.10.0, clause 5.3.10.1",
                                  "clause_title": "t", "rerank_score": 0.98, "text": "x"}]}
        return {"answer": "a [1]", "refused": False, "refusal_reason": "",
                "stage": "answered", "verdict": "grounded", "groundedness": 0.97,
                "claims": [{"text": "a", "citations": ["c"], "normative": "shall", "evidence": [
                    {"passage": 1, "citation": "c", "spans": [{"start": 0, "end": 1, "text": "x"}]}]}],
                "sources": [{"n": 1, "citation": "c"}]}

    monkeypatch.setattr(server, "_call", fake_call)
    found = server.search_specs("When does T310 start?")
    assert found["passages"][0]["citation"].startswith("TS 38.331")
    answered = server.ask_specs("When does T310 start?")
    assert answered["stopped_at"] == "answered" and answered["claims"][0]["normative"] == "shall"
    assert answered["claims"][0]["quotes"] == [{"citation": "c", "text": ["x"]}]


def test_unreachable_api_is_reported_not_raised(monkeypatch):
    monkeypatch.setattr(server, "BASE_URL", "http://127.0.0.1:9")
    assert "unreachable" in server.get_clause("38.331", "5.3.10.1")["error"]
