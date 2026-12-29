import json

import pytest

import src.config


@pytest.fixture(scope="module")
def client():
    import src.demo_backend as demo
    demo.DELAY.update(retrieve=0, generate=0, verify=0)
    src.config.DEMO_MODE = True
    import src.api.main as main
    main.DEMO_MODE = True
    from fastapi.testclient import TestClient
    with TestClient(main.app) as c:
        yield c


def test_health_and_samples(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["demo"] is True and h["release"] == 18
    assert len(client.get("/samples").json()["questions"]) == 4


def test_web_ui_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "SpecRAG" in r.text
    assert client.get("/static/app.js").status_code == 200
    assert "x-request-id" in r.headers


def test_grounded_answer(client):
    r = client.post("/ask", json={"question": "When is timer T310 started and stopped?"})
    body = r.json()
    assert r.status_code == 200
    assert body["stage"] == "answered" and body["verdict"] == "grounded"
    assert all(c["kept"] for c in body["claim_checks"])
    assert body["sources"][0]["citation"].startswith("TS 38.331")
    assert body["demo"] is True


def test_partial_answer_text_has_no_dropped_claim(client):
    body = client.post("/ask", json={"question": "What happens when T310 expires?"}).json()
    assert body["verdict"] == "partial"
    dropped = [c["text"] for c in body["claim_checks"] if not c["kept"]]
    assert dropped and all(d.rstrip(".") not in body["answer"] for d in dropped)


def test_gate_and_generation_refusals(client):
    gate = client.post("/ask", json={"question": "What is a good pizza dough recipe?"}).json()
    assert gate["refused"] and gate["stage"] == "gate"
    gen = client.post("/ask", json={"question": "What is the RRCQuantumResume message?"}).json()
    assert gen["refused"] and gen["stage"] == "generation" and gen["missing"]


def test_verify_off_skips_verification(client):
    body = client.post("/ask", json={"question": "What happens when T310 expires?",
                                     "verify": False}).json()
    assert body["verdict"] is None and body["claim_checks"] == []
    assert "timings_ms" in body and "verify" not in body["timings_ms"]


def test_request_validation(client):
    assert client.post("/ask", json={"question": "x"}).status_code == 422
    assert client.post("/ask", json={"question": "valid question", "top_k": 99}).status_code == 422


def test_stream_emits_one_event_per_stage(client):
    with client.stream("POST", "/ask/stream",
                       json={"question": "When is timer T310 started and stopped?"}) as r:
        text = "".join(r.iter_text())
    events = [line.split(":", 1)[1].strip() for line in text.splitlines()
              if line.startswith("event:")]
    assert events == ["plan", "retrieved", "gate", "generated", "verified", "done"]
    last = [line for line in text.splitlines() if line.startswith("data:")][-1]
    assert json.loads(last[5:])["verdict"] == "grounded"


def test_stream_stops_at_the_gate(client):
    with client.stream("POST", "/ask/stream", json={"question": "pizza recipe please"}) as r:
        text = "".join(r.iter_text())
    events = [line.split(":", 1)[1].strip() for line in text.splitlines()
              if line.startswith("event:")]
    assert events == ["plan", "retrieved", "gate", "done"]


def test_search_is_retrieval_only(client):
    body = client.post("/search", json={"question": "When is timer T310 started?"}).json()
    assert body["relevant"] is True
    scores = [p["rerank_score"] for p in body["passages"]]
    assert scores == sorted(scores, reverse=True)
    off = client.post("/search", json={"question": "pizza recipe"}).json()
    assert off["relevant"] is False


def test_clause_lookup(client):
    body = client.get("/clause", params={"spec": "38.331", "id": "5.3.10.2"}).json()
    assert body["found"] and body["clause_title"] == "Recovery of physical layer problems"
    assert client.get("/clause", params={"spec": "38.331", "id": "9.9.9"}).status_code == 404
    assert client.get("/clause", params={"spec": "bad", "id": "1"}).status_code == 422


def test_clause_references_in_both_directions(client):
    reest = client.get("/clause", params={"spec": "38.331", "id": "5.3.7.2"}).json()
    part = reest["parts"][0]
    link, = part["links"]
    assert part["text"][link["start"]:link["end"]] == "5.3.10.3" == link["clause_id"]
    rlf = client.get("/clause", params={"spec": "38.331", "id": "5.3.10.3"}).json()
    assert [c["clause_id"] for c in rlf["used_by"]] == ["5.3.7.2"]


def test_heading_only_clause_lists_what_is_inside(client):
    body = client.get("/clause", params={"spec": "38.331", "id": "5.3.10"}).json()
    assert body["found"] and body["parts"] == []
    assert body["clause_title"] == "Radio link failure related actions"
    assert body["citation"] == "TS 38.331 v18.10.0, clause 5.3.10"
    assert [c["clause_id"] for c in body["sections"]] == ["5.3.10.1", "5.3.10.2", "5.3.10.3"]


def test_answers_and_search_carry_links(client):
    for path in ("/ask", "/search"):
        body = client.post(path, json={"question": "When is timer T310 started and stopped?"}).json()
        passages = body.get("sources") or body.get("passages")
        assert [p["clause_id"] for p in passages if p["links"]] == ["5.3.7.2"]


def test_claims_carry_verbatim_evidence_and_removed_ones_none(client):
    body = client.post("/ask", json={"question": "What happens when T310 expires?"}).json()
    text = {s["n"]: s["text"] for s in body["sources"]}
    for check in body["claim_checks"]:
        assert bool(check["evidence"]) == check["kept"]
        for e in check["evidence"]:
            assert e["passage"] in check["passages"]
            for span in e["spans"]:
                assert text[e["passage"]][span["start"]:span["end"]] == span["text"]
    assert all(c["evidence"] for c in body["claims"])


def test_passages_are_returned_whole():
    from src import service
    long = "x" * 5000 + " the last condition"
    assert service._sources([{"text": long}])[0]["text"] == long
