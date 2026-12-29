"""
FastAPI service.

The one trap worth knowing about
--------------------------------
FastAPI runs on an ASGI event loop. A path function declared `async def`
runs ON that loop, and the loop is single-threaded. Our embedder, reranker
and NLI model are synchronous, CPU/GPU-bound calls that block for hundreds
of milliseconds to seconds. Put one inside an `async def` handler and it
blocks the entire event loop: not just that request, but every other
request, the health check, and the metrics endpoint. The server appears to
hang under trivial load, and nothing in the logs says why.

Two correct options. Either declare the handler `def` (not `async def`) and
let Starlette run it in its threadpool automatically, or keep it `async def`
and push the blocking work through `run_in_threadpool`. This file does the
second, explicitly, because naming the threadpool at the call site documents
the constraint where someone editing the handler will actually see it.

Models are loaded ONCE at startup, not per request. Loading bge-m3 takes
several seconds; doing that per request would dominate latency completely.

Endpoints
---------
    GET  /                 the web UI (web/index.html)
    GET  /health           liveness + index size
    GET  /samples          sample questions for the UI
    POST /ask              run the pipeline, return the final answer
    POST /ask/stream       same pipeline, one Server-Sent Event per stage
    POST /search           retrieval + gate only: cited passages, no LLM call
    GET  /clause           one clause by spec and clause id: full text, the
                           clauses it refers to and the ones that refer to it

The stream exists because a verified answer takes a few seconds and most of
that is spent in stages the user cannot see. Emitting each stage as it
finishes lets the UI show where the answer is (retrieved, gated, generated,
verified) and, when it refuses, exactly which control refused it.

`SPECRAG_DEMO=1` serves recorded sample questions instead of loading models
(see src/demo_backend.py).
"""
from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import iterate_in_threadpool, run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import service  # noqa: E402
from src.config import (  # noqa: E402
    API_HOST,
    API_PORT,
    CORS_ORIGINS,
    DEMO_MODE,
    FINAL_TOP_K,
    TARGET_RELEASE,
)

WEB_DIR = ROOT / "web"
log = logging.getLogger("specrag.api")

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.time()
    if DEMO_MODE:
        from src.demo_backend import demo_stack
        STATE["stack"] = demo_stack()
    else:
        log.info("loading retriever, generator and verifier ...")
        STATE["stack"] = await run_in_threadpool(service.load_stack, "nli")
    log.info("ready in %.1fs, %s chunks indexed%s", time.time() - t0,
             f"{STATE['stack'].chunks:,}", " (demo mode)" if DEMO_MODE else "")
    yield
    STATE.clear()


app = FastAPI(
    title="SpecRAG",
    description=f"Grounded question answering over Rel-{TARGET_RELEASE} 3GPP "
                "specifications, with citations, a relevance gate and "
                "per-claim verification.",
    version="2.0",
    lifespan=lifespan,
)

if CORS_ORIGINS:
    app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS,
                       allow_methods=["GET", "POST"], allow_headers=["*"])


@app.middleware("http")
async def request_id(request: Request, call_next):
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    response = await call_next(request)
    response.headers["x-request-id"] = rid
    return response


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    top_k: int = Field(FINAL_TOP_K, ge=1, le=20)
    verify: bool = True


class ClaimCheck(BaseModel):
    text: str
    score: float
    contradicted: bool
    kept: bool
    normative: str = "none"
    passages: list[int] = []
    detail: dict = {}
    evidence: list[dict] = []


class AskResponse(BaseModel):
    question: str
    answer: str
    refused: bool
    refusal_reason: str = ""
    stage: str                      # where it stopped: gate / generation / verification / answered
    groundedness: float | None = None
    verdict: str | None = None
    claims: list[dict] = []
    claim_checks: list[ClaimCheck] = []
    sources: list[dict] = []
    missing: str = ""
    invalid_citations: list[int] = []
    uncited_claims: int = 0
    timings_ms: dict = {}
    demo: bool = False


def _stack() -> service.Stack:
    stack = STATE.get("stack")
    if stack is None:
        raise HTTPException(503, "models still loading")
    return stack


@app.get("/health")
def health() -> dict:
    stack = STATE.get("stack")
    return {"status": "ok" if stack else "loading",
            "chunks": stack.chunks if stack else 0,
            "release": TARGET_RELEASE, "demo": bool(stack and stack.demo)}


@app.get("/samples")
def samples() -> dict:
    from src.demo_backend import SAMPLE_QUESTIONS
    return {"questions": SAMPLE_QUESTIONS}


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest) -> AskResponse:
    # The pipeline is blocking model code; it runs in the threadpool so the
    # event loop (and /health) stays responsive. See the module docstring.
    stack = _stack()
    out = await run_in_threadpool(service.answer, stack, req.question,
                                  req.top_k, req.verify)
    return AskResponse(**out)


@app.post("/ask/stream")
async def ask_stream(req: AskRequest):
    stack = _stack()

    async def events():
        # iterate_in_threadpool advances the blocking generator one stage at a
        # time off the event loop, so each stage is sent the moment it is done.
        try:
            async for event, payload in iterate_in_threadpool(
                    service.run(stack, req.question, req.top_k, req.verify)):
                yield {"event": event, "data": json.dumps(payload, ensure_ascii=False)}
        except Exception as exc:                                   # noqa: BLE001
            log.exception("pipeline failed")
            yield {"event": "error",
                   "data": json.dumps({"message": f"{type(exc).__name__}: {exc}"[:300]})}

    return EventSourceResponse(events(), ping=15)


class SearchRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    top_k: int = Field(FINAL_TOP_K, ge=1, le=20)


@app.post("/search")
async def search(req: SearchRequest) -> dict:
    stack = _stack()
    return await run_in_threadpool(service.search, stack, req.question, req.top_k)


@app.get("/clause")
async def clause(spec: str = Query(..., pattern=r"^\d{2}\.\d{3}$", examples=["38.331"]),
                 id: str = Query(..., min_length=1, max_length=200,
                                 description="A clause number, or the name of an "
                                             "un-numbered clause such as RRCSetup",
                                 examples=["5.3.10.1"])) -> dict:
    stack = _stack()
    out = await run_in_threadpool(service.clause, stack, spec, id)
    if not out["found"]:
        raise HTTPException(404, f"clause {id} of TS {spec} is not in the index")
    return out


# ---- web UI ----------------------------------------------------------------
if WEB_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")


if __name__ == "__main__":
    import uvicorn
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    uvicorn.run("src.api.main:app", host=API_HOST, port=API_PORT, reload=False)
