"""
Model Context Protocol server: 3GPP lookups for coding agents and IDE assistants.

Engineers writing 5G stack code, test suites or network automation already work
inside editors and agent tools that speak MCP. This server lets those tools pull
the exact Release-18 clause, with its version-pinned citation, instead of
answering protocol questions from memory.

It is a thin client over a running SpecRAG API, so one GPU box (or the hosted
service) serves every developer's editor:

    SPECRAG_URL=http://localhost:8000 python -m src.mcp_server        # stdio

Client configuration (any MCP client):

    {"mcpServers": {"specrag": {"command": "python",
                                "args": ["-m", "src.mcp_server"],
                                "cwd": "/path/to/SpecRAG-i",
                                "env": {"SPECRAG_URL": "http://localhost:8000"}}}}

Tools
-----
    search_specs   ranked passages + gate decision; no LLM call, fast and free
    get_clause     full text of one clause, every part, by spec and clause id,
                   with the clauses it refers to and the ones that refer to it
    ask_specs      the full pipeline: a cited, verified answer or a refusal
"""
from __future__ import annotations

import os

import httpx
from mcp.server.mcpserver import MCPServer

BASE_URL = os.getenv("SPECRAG_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = float(os.getenv("SPECRAG_TIMEOUT", "120"))
# A clause such as "General Registration" is referred to by dozens of others.
MAX_USED_BY = 40

mcp = MCPServer(
    "specrag",
    instructions=("Search and quote 3GPP Release-18 specifications (NR RRC/MAC/RLC/PDCP, "
                  "NG-RAN, 5GS architecture and procedures, NAS, security). Prefer "
                  "search_specs or get_clause; cite the returned citation strings."),
)


def _call(method: str, path: str, **kw) -> dict:
    try:
        r = httpx.request(method, f"{BASE_URL}{path}", timeout=TIMEOUT, **kw)
    except httpx.HTTPError as exc:
        return {"error": f"SpecRAG API unreachable at {BASE_URL}: {exc}"}
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        return {"error": f"HTTP {r.status_code}: {detail}"}
    return r.json()


def _passage(p: dict) -> dict:
    return {"n": p["n"], "citation": p["citation"], "title": p.get("clause_title", ""),
            "score": p.get("rerank_score"), "text": p.get("text", "")}


@mcp.tool()
def search_specs(question: str, top_k: int = 6) -> dict:
    """Find the 3GPP Release-18 passages most relevant to a question.

    Returns ranked passages with version-pinned citations (e.g. "TS 38.331
    v18.10.0, clause 5.3.10.1") and whether the best one clears the relevance
    gate. If `relevant` is false, the indexed specifications probably do not
    cover the question: say so rather than answering from memory.
    """
    out = _call("POST", "/search", json={"question": question, "top_k": top_k})
    if "error" in out:
        return out
    return {"relevant": out["relevant"], "reason": out["reason"],
            "top_score": out["top_score"],
            "passages": [_passage(p) for p in out["passages"]]}


@mcp.tool()
def get_clause(spec: str, clause_id: str) -> dict:
    """Return the full text of one clause, e.g. spec="38.331", clause_id="5.3.10.1".

    `refers_to` lists the clauses this text points at ("as specified in 5.3.11").
    A requirement often continues there, so follow the ones that matter with
    another call. `used_by` lists clauses that point at this one, which is what a
    change here may affect; `used_by_total` is the full count. `clause_id` differs
    from `asked` when the clause asked for is short and indexed as part of its
    parent. A clause with `sections` and no `text` is only a heading.
    """
    out = _call("GET", "/clause", params={"spec": spec, "id": clause_id})
    if "error" in out:
        return out

    def entry(c: dict) -> dict:
        return {"spec": c["spec"], "clause_id": c["clause_id"], "title": c["clause_title"]}

    refers_to = {(link["spec"], link["clause_id"]): entry(link)
                 for part in out["parts"] for link in part["links"]}
    return {"asked": out["asked"], "clause_id": out["clause_id"], "title": out["clause_title"],
            "citation": out["citation"], "text": [p["text"] for p in out["parts"]],
            "sections": [entry(c) for c in out["sections"]],
            "refers_to": list(refers_to.values()),
            "used_by": [entry(c) for c in out["used_by"][:MAX_USED_BY]],
            "used_by_total": len(out["used_by"])}


@mcp.tool()
def ask_specs(question: str, verify: bool = True) -> dict:
    """Answer a question from the specifications, citing clause and version.

    Each claim comes with `quotes`: the lines of the cited clause closest to it,
    verbatim. Quote those when wording matters. A claim without quotes is
    worded too differently from its source to point at a line; read the clause
    with get_clause before relying on it.

    Each claim is checked against its cited passage when `verify` is true; a
    refusal names the control that stopped the answer (gate, generation or
    verification). Slower than search_specs because it calls the model.
    """
    out = _call("POST", "/ask", json={"question": question, "verify": verify})
    if "error" in out:
        return out
    return {
        "answer": out["answer"], "refused": out["refused"],
        "refusal_reason": out["refusal_reason"], "stopped_at": out["stage"],
        "verdict": out["verdict"], "groundedness": out["groundedness"],
        "claims": [{"text": c["text"], "citations": c["citations"],
                    "normative": c["normative"],
                    "quotes": [{"citation": e["citation"],
                                "text": [s["text"] for s in e["spans"]]}
                               for e in c.get("evidence", [])]}
                   for c in out["claims"]],
        "sources": [{"n": s["n"], "citation": s["citation"]} for s in out["sources"]],
    }


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
