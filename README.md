# SpecRAG

**Retrieval-augmented Q&A over official 3GPP Release-18 specifications.**

Ask a question about NR RRC procedures, 5G security, or NAS signaling and get an answer grounded in the actual standard text — with citations, not hallucinations.

<p>
  <img alt="Python" src="https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="ChromaDB" src="https://img.shields.io/badge/index-ChromaDB%20%2B%20BM25-6E56CF">
  <img alt="Gemini" src="https://img.shields.io/badge/generation-Gemini%203.5%20Flash-4285F4?logo=googlegemini&logoColor=white">
  <img alt="status" src="https://img.shields.io/badge/corpus-9%2C577%20chunks%20%C2%B7%20Rel--18-2f9e44">
</p>

<p align="center">
  <img src="assets/ui-partial.jpg" alt="SpecRAG web app: the pipeline rail, a partial answer with one unsupported claim removed, the source lines quoted under each claim, and the same lines highlighted in the retrieved passage" width="100%">
</p>

**Who it is for.** Protocol, RAN and core-network engineers, test and
conformance teams, and anyone writing 5G stack code who needs *the clause*,
not a plausible paraphrase. Telecom standards run to tens of thousands of
pages, they are revised every few months, and a wrong answer about a timer or
an information element becomes a field bug. General chat assistants answer
from memory and blend releases; SpecRAG answers from the pinned text, shows
its sources, and refuses when the text is not there.

## See the words behind each claim

A citation such as "clause 5.3.10.3" still leaves you a page to read before you
can trust the answer. Under each claim, SpecRAG quotes the lines of the cited
clause that it rests on. Click the quote to see those lines highlighted in the
passage, or copy it together with its citation for a change request or a bug
report.

```
Upon T310 expiry in the PCell, the UE shall consider radio link failure to be detected for the MCG.

  1> upon T310 expiry in PCell; or
  [...]
  2> consider radio link failure to be detected for the MCG, i.e. RLF;
  (TS 38.331 v18.10.0, clause 5.3.10.3)
```

The quote is always verbatim text from the index, never written by the model. It
is found by word overlap ([`src/evidence.py`](src/evidence.py)), with no extra
model call, and shows *where* to look. Whether the passage supports the claim is
still the verifier's decision. Claims that were removed get no quote, and neither
does a claim worded too differently from its source to point at a line.

The same data is in the API (`evidence` on every claim, as offsets into the
passage text) and in the MCP tool `ask_specs` (`quotes`).

## Follow a requirement from clause to clause

"Perform the actions as specified in 5.3.11" is half a requirement. Clause
numbers in every passage are links: click one to read that clause next to the
answer, go on from there, and step back with the browser's back button. The
address (`/?clause=38.331/5.3.10.3`) can be shared.

Each clause also lists the clauses that refer *to* it, in its own document and in
the others, which is where to look when a change request touches it.

References are read from the text by [`src/clauses.py`](src/clauses.py), without a
model: `clause 5.3.10.3`, `clauses 5.1 and 5.2 of TS 38.321 [3]`,
`TS 38.214 [19], clause 5.2.1.2`, `[6, TS 38.214]`, and the bare
`as specified in 5.3.11` of TS 38.331. A number becomes a link only if that clause
is in the index; references to other documents (RFCs, IEEE, specs outside the
corpus) stay plain text. On a public copy of the 15 specs this gives 13,301 links,
and all of a random sample of 60 led to the clause the sentence names.

The same data is in the API (`links` on every passage, `sections` and `used_by` on
`GET /clause`) and in the MCP tool `get_clause` (`refers_to`, `used_by`).

## What's new in 2.0

| | |
|---|---|
| **Web app** | A new front end served by the API itself: ask a question and watch each stage (understand, retrieve, gate, generate, verify) finish live over Server-Sent Events. Citations in the answer are linked to the passages, every claim shows its groundedness score, removed claims are struck through with the reason, and refusals name the control that refused. Light and dark themes, keyboard-first, works on a phone. |
| **API for integrations** | `POST /ask/stream` (per-stage events), `POST /search` (cited passages and the gate decision with no LLM call, fast and free), `GET /clause` (full text of a clause by id), request ids, CORS, health. OpenAPI docs at `/docs`. |
| **MCP server** | `python -m src.mcp_server` exposes `search_specs`, `get_clause` and `ask_specs` to any MCP-capable editor or agent, so code assistants quote the standard instead of guessing. |
| **Runs anywhere** | Device is auto-detected (CPU fallback instead of a crash), settings via `SPECRAG_*` env vars, a Dockerfile, and **demo mode** (`SPECRAG_DEMO=1`) that serves recorded sample questions with no GPU, index or key. |
| **Answer safety fixes** | See [Fixed in 2.0](#fixed-in-20). |
| **Tests and CI** | Tests covering retrieval fusion and the gate, citation validation, the verification policy, retries, ingestion helpers, the API, the stream and the MCP tools. Lint and tests run on every push (Python 3.11 and 3.12). |

### Fixed since 2.0

- **Some clauses could not be opened, or only in part.** `GET /clause`, `get_clause`
  and questions that name a clause found nothing for a clause that is only a
  heading or that was folded into its parent, and returned at most 20 parts of a
  long one (TS 23.502 clause 4.2.2.2.2 has more).

- **Short clauses were filed under a clause they are not part of.** A clause too
  short to retrieve alone is folded into its parent. When the parent was only a
  heading, it went to whichever earlier clause had a higher heading level: TS
  38.322 clause 5.1.3 could be indexed, and cited, as clause 4.4. Folding now
  follows the document outline, and a short clause whose parents have no text
  keeps its own number. On a public copy of the 15 specs, with token counts
  estimated from length, 590 of 617 folded clauses were in the wrong place; now
  none are. **An index built before this fix has to
  be rebuilt**: run `python -m src.ingest.chunk` and the indexing steps in
  [SETUP.md](SETUP.md) again. The figures under Results were measured on the
  earlier index.

### Fixed in 2.0

- **A partial answer still served the claim it had removed.** Verification
  dropped the unsupported claim from the claim list but left it in the answer
  prose, under a "Partial" badge that said it was gone. The served text is now
  rebuilt from the surviving claims, each with its passage numbers.
- **Uncited claims could reach the user.** Citation validation only refused
  when *every* claim was uncited; with verification off, an uncited claim was
  served next to cited ones. Uncited claims are now dropped and counted, and an
  "answerable" reply with no checkable claim is refused.
- **Naming a spec did not keep other specs out.** "In TS 38.331, ..." filtered
  the dense search, but BM25 hits from other specs re-entered through fusion.
  The spec filter now applies to every candidate.
- **An unreadable judge reply vetoed the whole answer.** The LLM judge parsed
  its score with `split()[0]`, so a reply like `Score: 0.9` became 0 *and* was
  flagged as a contradiction, which refuses everything. Scores are now parsed
  robustly, and unreadable output counts as "not supported", not "contradicted".
- **`True` was read as passage 1**, and unknown normative labels were passed
  through; both are now validated.
- **CPU-only machines crashed** on model load because the device was hard-coded
  to CUDA.

## Use it

```bash
# Full stack (index built per SETUP.md, GEMINI_API_KEY in .env)
uvicorn src.api.main:app --port 8000          # open http://localhost:8000

# No GPU, no index, no key: the same UI on recorded sample questions
SPECRAG_DEMO=1 uvicorn src.api.main:app --port 8000
```

```bash
# Retrieval only: cited passages + gate decision, no LLM call
curl -s localhost:8000/search -H 'content-type: application/json' \
  -d '{"question": "When does the UE start T310?", "top_k": 4}'

# One clause, every part, by id
curl -s 'localhost:8000/clause?spec=38.331&id=5.3.10.1'

# Full pipeline, one Server-Sent Event per stage
curl -N localhost:8000/ask/stream -H 'content-type: application/json' \
  -d '{"question": "When is timer T310 started and stopped?"}'
```

| Endpoint | What it returns |
|---|---|
| `POST /ask` | Final answer: text, claims with citations and the supporting lines, per-claim checks, verdict, groundedness, sources, timings, and the stage that refused (if any) |
| `POST /ask/stream` | The same, as events: `plan`, `retrieved`, `gate`, `generated`, `verified`, `done` |
| `POST /search` | Ranked passages in full, with citations and reranker scores, and whether the gate would pass |
| `GET /clause?spec=&id=` | Full text of one clause, all parts, with its citation, the clauses it refers to and the ones that refer to it |
| `GET /health` | Status, indexed chunk count, release, demo flag |

**In your editor or agent (MCP):**

```json
{"mcpServers": {"specrag": {"command": "python", "args": ["-m", "src.mcp_server"],
  "cwd": "/path/to/SpecRAG-i", "env": {"SPECRAG_URL": "http://localhost:8000"}}}}
```

**Docker:** `docker build -t specrag . && docker run -p 8000:8000 -v "$PWD/data:/app/data" --env-file .env specrag`
(add `--build-arg WITH_MODELS=0` and `-e SPECRAG_DEMO=1` for the demo image).

<details>
<summary><b>More screens</b>: dark theme, and a refusal at the relevance gate</summary>
<br>
<img src="assets/ui-dark.jpg" alt="Grounded answer in the dark theme" width="100%">
<img src="assets/ui-gate.jpg" alt="An off-topic question refused at the relevance gate before any model call" width="100%">
</details>

---

## Why this exists

3GPP specifications are precise, cross-referenced, and *hostile* to keyword search. The same acronym means different things across series, requirements ("shall") are conditioned on clauses two pages away, and mixing spec releases silently produces answers that are internally consistent and completely wrong. Generic RAG-over-PDF tooling ignores all of this. SpecRAG is built around it.

## What makes it different

<table>
<tr><td width="34"><b>1</b></td><td><b>Version pinning is load-bearing, not cosmetic.</b><br>Every spec is resolved to a single 3GPP Release (18, "5G-Advanced") at download time, and the exact version is written to a manifest. Rel-15 and Rel-18 text can flatly contradict each other — retrieval doesn't know that, so the pipeline has to.</td></tr>
<tr><td><b>2</b></td><td><b>Chunking respects the clause tree, not the page.</b><br>The parser walks the docx body in document order (not python-docx's disconnected paragraph/table lists) to keep a <code>shall</code> and its triggering condition in the same chunk. Tables become GFM markdown; ASN.1 blocks are kept intact by paragraph style, not regex guessing.</td></tr>
<tr><td><b>3</b></td><td><b>A relevance gate before the LLM ever runs.</b><br>Hybrid dense + BM25 retrieval is fused (RRF) and reranked; below a calibrated score threshold, the system refuses rather than lets the LLM improvise from noise.</td></tr>
<tr><td><b>4</b></td><td><b>Answers are checked against source text before being shown.</b><br>An NLI verification pass grades every generated claim <em>Grounded</em>, <em>Partial</em> (unsupported parts stripped), or <em>Refused</em> — so a wrong answer about a protocol parameter doesn't quietly ship.</td></tr>
</table>

## Pipeline

```mermaid
flowchart LR
    A[3gpp.org FTP] -->|version-pinned<br/>download| B[.zip]
    B -->|LibreOffice<br/>headless| C[.docx]
    C -->|clause-tree<br/>parser| D[JSONL clauses]
    D -->|token-budgeted<br/>chunking| E[chunks]
    E --> F[(ChromaDB<br/>dense)]
    E --> G[(BM25<br/>sparse)]
    F --> H[RRF fusion<br/>+ rerank]
    G --> H
    H -->|relevance gate| I[Gemini 3.5 Flash<br/>generation]
    I --> J[NLI<br/>verification]
    J --> K[Grounded / Partial /<br/>Refused answer]

    classDef done fill:#2f9e44,stroke:#2f9e44,color:#fff
    class A,B,C,D,E,F,G,H,I,J,K done
```

## Status

The full pipeline is built and the index is live: **9,577 chunks / 4.94M tokens
across 15 Release-18 specs**, embedded with bge-m3 and indexed in both ChromaDB
and BM25.

| Stage | Module | State |
|---|---|---|
| Download + version pin | `src/ingest/download.py` | ✅ Done |
| `.doc` → `.docx` normalization | `src/ingest/convert.py` | ✅ Done |
| Clause-tree parsing | `src/ingest/parse_docx.py` | ✅ Done |
| Structure-aware chunking | `src/ingest/chunk.py` | ✅ Done — 0 orphaned conditions |
| Dense index (bge-m3 → ChromaDB) | `src/index/` | ✅ Done — 9,577 vectors |
| Sparse index (BM25, hand-rolled) | `src/index/bm25_store.py` | ✅ Done — 53,134 terms |
| Retrieval (RRF fusion + rerank) | `src/retrieval/` | ✅ Done |
| Generation (Gemini) | `src/generation/answer.py` | ✅ Done |
| Verification (NLI + LLM judge) | `src/verification/` | ✅ Done |
| API (FastAPI, SSE stream, search, clause lookup) | `src/api/main.py` | ✅ Done |
| Web app (streaming pipeline view) | `web/` | ✅ Done |
| MCP server | `src/mcp_server.py` | ✅ Done |
| UI (Streamlit, legacy) | `src/ui/app.py` | ✅ Done |
| Gate calibration | `eval/calibrate.py` | ✅ Done — threshold fitted |
| Ablation study | `eval/run_eval.py` | ✅ Done — retrieval + answer arms |

## Results

### Retrieval ablation (55 answerable questions)

Each arm is the real pipeline with stages switched off, not a re-implementation
— `Retriever()` takes the ablation flags directly, so an arm cannot accidentally
flatter itself.

| Arm | Recall@6 | Recall@20 | MRR@20 | nDCG@6 | s/query |
|---|---|---|---|---|---|
| A — dense only | 0.818 | 0.945 | 0.588 | 0.635 | 0.05 |
| B — + hybrid (BM25 + RRF) | 0.855 | **0.927** | 0.660 | 0.703 | 0.04 |
| C — + cross-encoder rerank | 0.855 | 0.927 | **0.679** | 0.704 | 1.74 |

Read honestly, this table says three things, and only the first is flattering:

- **Hybrid retrieval earns its place.** Recall@6 +3.7pts, MRR +7.2pts, nDCG
  +6.8pts, at no measurable latency cost. Exact-term matching is worth a lot in
  a corpus this full of acronyms and IE names.
- **Hybrid also *costs* recall deeper in the list** — Recall@20 drops from 0.945
  to 0.927. RRF pulls BM25 hits into the candidate pool that displace dense hits
  which were further down but still correct. Better at the top, slightly worse
  at the tail.
- **The cross-encoder barely moves retrieval metrics** (+1.9pts MRR, +0.1pt
  nDCG) while costing ~40× the latency. Its real justification in this system is
  not ranking — it is that it produces the score the relevance gate needs. There
  is no gate without it.

### Answer ablation (55 answerable + 22 unanswerable)

These three arms retrieve identically — arm C's retrieval — and differ only in
what they refuse. A non-refused answer to an unanswerable question is a
hallucination by construction, so that column needs no human labelling.

| Arm | Hallucination rate | Coverage | Gold-citation rate | Faithfulness |
|---|---|---|---|---|
| C — no gate, no verification | **0.0%** | 96.4% | 84.9% | — |
| D — + relevance gate | **0.0%** | 85.5% | 87.2% | — |
| E — + groundedness verification | **0.0%** | 43.6% | 83.3% | 0.933 |

**The headline result is real but it is not the one the design predicted.**
Hallucination rate is 0% across all three arms — including arm C, with both the
gate and verification switched off. The gate did not cause that number, and
saying otherwise would misread the table.

What actually catches the out-of-scope questions is **control #3**: the
generation schema has an explicit `answerable: false` field, and the model uses
it on all 22. Giving refusal its own output slot — rather than making it compete
with a fluent guess in the same slot — turns out to do the heavy lifting here.

That leaves the gate and the verifier costing coverage for no measured safety
gain on this set: 96.4% → 85.5% → 43.6%. The honest reading of each:

- **The gate (arm D)** buys two things the table cannot show. It refuses without
  spending an LLM call, and it does not depend on the model cooperating — if a
  future model ignored the schema, control #3 would fail silently and the gate
  would not. It is insurance, and this eval set never files a claim. It also
  raised gold-citation from 84.9% to 87.2%, so the questions it dropped were
  ones the retriever was weak on anyway.
- **The verifier (arm E)** is over-refusing, and the cause is the NLI model, not
  the policy. `nli-deberta-v3-base` was trained on short everyday sentence pairs
  and is out of distribution on 900-token clauses of 3GPP legalese; on the
  answers it refuses, *no* claim clears the bar. Because per-claim scores are
  sharply bimodal (p25 0.05, median 0.89), lowering `PARTIAL_THRESHOLD` would not
  recover them — there is nothing in the middle to recover. Note also that
  `--judge both` would refuse *more*, not less: the two-judge rule takes the
  minimum, so adding a judge can only lower a score.

  Faithfulness of 0.933 on what it does serve says the surviving claims are
  solidly grounded. The fix is a verifier that can read this register — an
  NLI model fine-tuned on technical text, or the LLM judge alone rather than as
  a minimum — not a threshold tweak.

  A concrete instance, from `python -m src.demo` on clause 5.3.3.7: thirteen
  claims, seven scoring 0.97–1.00, one flagged CONTRADICTED at 0.00 — and the
  policy "any contradicted claim refuses outright" discarded the whole answer.
  The flagged claim (`the UE shall set locationInfo to include
  commonLocationInfo`) is not actually contradicted by its passage; it is an NLI
  false positive of exactly the kind this model produces on legalese. So one
  unreliable signal currently holds veto power over seven reliable ones.

  That policy has **deliberately been left as it is.** Loosening a safety control
  because it is inconvenient is how these systems rot, and the contradiction veto
  is correct when the judge is trustworthy. The defensible change is to make the
  veto conditional on the LLM judge — which can read this register — rather than
  on the NLI model, and that needs validating on a larger evaluation set than
  the one here. It is written down rather than quietly tuned away.

An earlier version of arm E measured **18.2%** coverage. That was a bug, not a
result: `verify()` gated the whole answer on the MEAN claim score, and with a
bimodal distribution the mean lands in the empty middle. One answer scored claims
`[0.87, 0, 0, 0, 0.98, 0, 0, 0, 0.81, 0.3, 0.97, 0.92, 0.98, 0.99, 0.99, 0.93]`
→ mean 0.55 → refused, discarding nine well-supported claims. The policy is now
per-claim, which is what the module always documented.

### Gate calibration

`RERANK_SCORE_THRESHOLD` was a placeholder of `0.0`. Calibration found that the
reranker emits **sigmoid outputs in [0, 1]**, not the signed logits the code
assumed — so `score < 0.0` was never true and **the gate had never fired once**.

Fitted on the 77-question gold set (`eval/calibrate.py`), maximising
correct-refusal subject to a 10% false-refusal budget:

| | |
|---|---|
| **Threshold** | **0.90** |
| Refuses unanswerable | 77% (17/22) |
| Refuses answerable (the price) | 4% (2/55) |
| Youden's J optimum (reference) | 0.90 — agrees |

The 5 out-of-scope questions that still get through are all *plausible fiction*
— `RRCQuantumResume`, `drx-NeuralInactivityTimer`, `Predictive Buffer Status
Report`. They reuse real 3GPP vocabulary, so the reranker legitimately finds
related passages and scores them high. Catching those is precisely the job of
controls #3 and #4 downstream.

### How the gold set was built, and where it flatters the numbers

`eval/gold.jsonl` is 55 answerable questions with verified clause labels plus 22
unanswerable ones. Every gold clause was checked to exist in the chunked corpus
before use — a label pointing at a clause that isn't there makes recall silently
wrong rather than visibly broken.

Three caveats a reader should apply to the numbers above:

- **The questions were written from clause titles**, so their wording overlaps
  the target more than a real engineer's phrasing would. Recall@6 of 0.855 is
  therefore an optimistic ceiling, not a field estimate. The honest fix is
  questions written from clause *bodies* by someone who has not seen the titles.
- **55 questions is small.** A single question is worth 1.8 points of recall, so
  differences under ~4 points between arms are inside the noise. The hybrid gain
  (+3.7) is at the edge of that; the rerank gain (+0.0 recall) is not
  distinguishable from zero.
- **The unanswerable set is deliberately tiered** (off-domain, adjacent-tech,
  plausible fiction) rather than sampled from real traffic. That makes the
  correct-refusal rate a measure of *which kinds* of out-of-scope question the
  gate catches, which is more useful here than a single blended percentage — but
  it is not a traffic-weighted number.

### `temperature=0` is not reproducibility

Worth stating because the code comments claim temperature 0 is what makes these
numbers reproducible, and that turns out to be only half true.

The **retrieval** arms reproduced bit-exactly across three separate runs
(0.818 / 0.945 / 0.588 / 0.635 for arm A every time) — everything there is local
and deterministic. The **answer** arms did not: arm C's coverage came out 0.909
on one run and 0.964 on another, with identical code and configuration. That is
three questions changing their mind about whether the passages answered them.

Hosted LLM inference is not bit-reproducible even at temperature 0 — batching,
kernel selection and server-side changes all move it. So temperature 0 removes
*sampling* variance, which is worth having, but it does not give a fixed number.
Any single answer-arm figure below should be read with roughly ±3pts of run-to-run
noise, and a difference between two arms smaller than that is not a finding.

## Corpus (Release 18)

<details>
<summary><b>15 specs across RAN, core network, security, and vocabulary</b> — click to expand</summary>
<br>

| Series | Spec | Title |
|---|---|---|
| RAN | 38.300 | NR and NG-RAN Overall Description |
| RAN | 38.331 | NR RRC Protocol Specification |
| RAN | 38.321 | NR MAC Protocol Specification |
| RAN | 38.322 | NR RLC Protocol Specification |
| RAN | 38.323 | NR PDCP Protocol Specification |
| RAN | 38.401 | NG-RAN Architecture Description |
| RAN | 38.211 | NR Physical Channels and Modulation |
| RAN | 38.212 | NR Multiplexing and Channel Coding |
| RAN | 38.213 | NR Physical Layer Procedures for Control |
| RAN | 38.214 | NR Physical Layer Procedures for Data |
| Core | 23.501 | System Architecture for the 5G System |
| Core | 23.502 | Procedures for the 5G System |
| Core | 24.501 | NAS Protocol for 5G System |
| Security | 33.501 | Security Architecture and Procedures for 5G System |
| Vocabulary | 21.905 | Vocabulary for 3GPP Specifications |

</details>

## Quick start

A CUDA GPU is needed to *build* the index (embedding this corpus on CPU is
impractically slow). Serving works on CPU, and demo mode needs nothing.

```powershell
python -m venv venv; .\venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
copy .env.example .env        # then paste your Gemini key
python -m src.index.embedder --self-test
```

**[SETUP.md](SETUP.md) is the full reference** — install, the complete run order
for every stage, the two checks that gate an index build, and a troubleshooting
table. It is deliberately the only place those commands live.

Design rationale lives in the code: every module's docstring explains *why* it
is built the way it is and what breaks otherwise. `src/config.py` holds every
tunable in one file, with the reasoning for each value beside it.


## Project layout

```
SpecRAG-i/
├── src/
│   ├── config.py          # every tunable constant — thresholds, model names, paths
│   ├── evidence.py        # which lines of a passage a claim rests on
│   ├── service.py         # one orchestration path for the API, stream and UI
│   ├── demo_backend.py    # recorded sample questions for demo mode
│   ├── mcp_server.py      # MCP tools: search_specs, get_clause, ask_specs
│   ├── ingest/
│   │   ├── download.py    # version-pinned fetch from 3gpp.org
│   │   ├── convert.py     # .doc -> .docx via LibreOffice headless
│   │   └── parse_docx.py  # docx -> clause-tree JSONL
│   │   └── chunk.py       # clause tree -> chunks, conditions preserved
│   ├── index/              # bge-m3 embedder, ChromaDB store, BM25, build
│   ├── clauses.py          # which clauses exist and how they refer to each other
│   ├── retrieval/          # RRF fusion + cross-encoder rerank + gate
│   ├── generation/         # Gemini answer synthesis, citation validation
│   ├── verification/       # NLI + LLM-judge grounding checks
│   ├── llm_retry.py        # backoff for transient Gemini failures
│   ├── api/                # FastAPI service
│   └── ui/                 # Streamlit front end (legacy)
├── web/                    # web app: index.html, app.css, app.js (no build step)
├── tests/                  # pytest suite, no GPU or API key needed
├── eval/                   # gold set, gate calibration, ablation harness
├── data/                    # raw/docx/parsed/chunks/index — gitignored except manifest
├── Dockerfile
├── pyproject.toml
├── SETUP.md
└── requirements.txt
```

## Tech stack

Python 3.11 · PyTorch (CUDA) · sentence-transformers (`BAAI/bge-m3`) · `bge-reranker-v2-m3` · ChromaDB · rank-bm25 · Gemini 3.5 Flash · cross-encoder NLI · FastAPI + Server-Sent Events · vanilla JS web app · MCP · pytest + GitHub Actions · Docker
