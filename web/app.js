// SpecRAG web UI. No build step: plain ES modules, served by the API.
//
// The answer is streamed from POST /ask/stream as Server-Sent Events, one per
// pipeline stage, and each event updates the rail, the answer card or the
// evidence list as soon as it arrives. EventSource only supports GET, so the
// stream is read with fetch() and parsed here.

const $ = (sel) => document.querySelector(sel);
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
};

const form = $("#askForm");
const q = $("#q");
const goBtn = $("#goBtn");
const rail = $("#rail");
const results = $("#results");
const verdictEl = $("#verdict");
const body = $("#answerBody");
const claimsEl = $("#claims");
const foot = $("#answerFoot");
const passagesEl = $("#passages");

const STEPS = ["plan", "retrieved", "gate", "generated", "verified"];
let threshold = 0.9;
let controller = null;

// ---------- theme ----------
const savedTheme = localStorage.getItem("specrag-theme");
const systemDark = matchMedia("(prefers-color-scheme: dark)").matches;
document.documentElement.dataset.theme = savedTheme || (systemDark ? "dark" : "light");
$("#themeBtn").addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  localStorage.setItem("specrag-theme", next);
});

// ---------- startup: corpus line + samples ----------
fetch("/health").then((r) => r.json()).then((h) => {
  const n = h.chunks ? `${h.chunks.toLocaleString()} passages` : "index loading";
  $("#corpus").textContent = `3GPP Release ${h.release} · 15 specifications · ${n}`;
  $("#demoPill").hidden = !h.demo;
}).catch(() => { $("#corpus").textContent = "API unreachable"; });

fetch("/samples").then((r) => r.json()).then(({ questions }) => {
  const box = $("#samples");
  for (const text of questions) {
    const b = el("button", null, text);
    b.type = "button";
    b.addEventListener("click", () => { q.value = text; ask(); });
    box.append(b);
  }
}).catch(() => {});

q.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey || !e.shiftKey)) {
    e.preventDefault();
    ask();
  }
});
form.addEventListener("submit", (e) => { e.preventDefault(); ask(); });

// ---------- rail ----------
function setStep(step, state, note = "") {
  const li = rail.querySelector(`[data-step="${step}"]`);
  if (!li) return;
  li.className = state;
  li.querySelector("i").textContent = note;
}
function resetRail() {
  STEPS.forEach((s, i) => setStep(s, i === 0 ? "run" : ""));
}
function skipFrom(step) {
  STEPS.slice(STEPS.indexOf(step)).forEach((s) => setStep(s, "skip", "not run"));
}

// ---------- rendering ----------
function setVerdict(label, cls) {
  verdictEl.textContent = label;
  verdictEl.className = `verdict ${cls || ""}`;
}

// `spans` are the lines of passage n behind one claim, highlighted on click.
function citeButton(n, spans) {
  const b = el("button", "cite", String(n));
  b.type = "button";
  b.title = `Show passage ${n}`;
  b.addEventListener("mouseenter", () => highlight(n, true));
  b.addEventListener("mouseleave", () => highlight(n, false));
  b.addEventListener("click", () => openPassage(n, spans));
  return b;
}

// Turns "... text [1] more [2, 4]" into text nodes and citation buttons.
function renderCited(text, into) {
  const parts = text.split(/(\[\d+(?:\s*,\s*\d+)*\])/g);
  for (const part of parts) {
    const m = part.match(/^\[([\d,\s]+)\]$/);
    if (m) m[1].split(",").map((s) => Number(s.trim())).forEach((n) => into.append(citeButton(n)));
    else if (part) into.append(document.createTextNode(part));
  }
}

function renderAnswerText(text) {
  body.replaceChildren();
  for (const para of text.split(/\n{2,}/)) {
    const p = el("p");
    renderCited(para.trim(), p);
    body.append(p);
  }
}

function skeleton() {
  body.replaceChildren(el("div", "skeleton"), el("div", "skeleton"), el("div", "skeleton"));
}

const STAGE_TEXT = {
  gate: ["Refused before the model was called", "No passage scored above the relevance threshold, so nothing was generated and nothing could be invented."],
  generation: ["The passages do not answer this", "The model read the passages and reported that they do not contain the answer."],
  verification: ["Refused after verification", "The draft answer did not survive the claim-by-claim check against its sources."],
};

function renderRefusal(stage, answer, reason, missing) {
  const [title, explain] = STAGE_TEXT[stage] || ["Refused", ""];
  const box = el("div", "refusal");
  box.append(el("strong", null, title), el("p", null, explain));
  if (missing) box.append(el("p", null, missing));
  box.append(el("div", "reason", reason));
  body.replaceChildren(box);
  if (answer) body.append(el("p", "muted", answer));
}

// The source's own words for a claim: click to see them in the passage, or copy
// them with the citation, ready for a change request or a bug report.
function quoteBlock({ passage, citation, spans }) {
  const box = el("div", "quote");
  const text = el("button", "q-text");
  text.type = "button";
  text.title = `Show these lines in passage ${passage}`;
  spans.forEach((s, i) => {
    if (i && spans[i - 1].end + 1 < s.start) text.append(el("span", "gap", "…"));
    text.append(el("span", null, s.text));
  });
  text.addEventListener("click", () => openPassage(passage, spans));
  const copy = el("button", "q-copy", "Copy");
  copy.type = "button";
  copy.title = "Copy the quote with its citation";
  copy.addEventListener("click", async () => {
    const quote = spans.map((s, i) => (i && spans[i - 1].end + 1 < s.start ? "[...]\n" : "") + s.text).join("\n");
    try {
      await navigator.clipboard.writeText(`${quote}\n(${citation})`);
      copy.textContent = "Copied";
    } catch {
      copy.textContent = "Not allowed";
    }
    setTimeout(() => { copy.textContent = "Copy"; }, 1600);
  });
  box.append(text, copy);
  return box;
}

function renderClaims(checks, drafted) {
  claimsEl.replaceChildren();
  const list = checks.length ? checks : drafted.map((c) => ({ ...c, score: null, kept: true }));
  if (!list.length) return;
  claimsEl.append(el("h3", null, checks.length ? "Claims, checked against their sources" : "Claims"));
  list.forEach((c, i) => {
    const row = el("div", `claim${c.kept ? "" : " dropped"}`);
    row.style.animationDelay = `${i * 70}ms`;
    row.append(el("p", null, c.text));
    const tags = el("div", "tags");
    if (c.normative && c.normative !== "none") tags.append(el("span", `tag ${c.normative.startsWith("shall") ? "shall" : ""}`, c.normative));
    const spansOf = (n) => c.evidence?.find((e) => e.passage === n)?.spans;
    (c.passages || []).forEach((n) => tags.append(citeButton(n, spansOf(n))));
    row.append(tags);
    if (c.kept) (c.evidence || []).forEach((e) => row.append(quoteBlock(e)));
    if (c.score != null) {
      const s = el("div", "score");
      const mini = el("div", "mini");
      const fill = el("span");
      mini.append(fill);
      s.append(el("output", null, c.score.toFixed(2)), mini);
      row.append(s);
      requestAnimationFrame(() => requestAnimationFrame(() => { fill.style.width = `${Math.round(c.score * 100)}%`; }));
    }
    if (!c.kept) row.append(el("div", "why", c.contradicted ? "Removed: contradicted by its cited passage" : "Removed: not supported by its cited passage"));
    claimsEl.append(row);
  });
}

function renderPassages(sources) {
  passagesEl.replaceChildren();
  $("#evCount").textContent = sources.length ? `· ${sources.length}` : "";
  $("#evNote").textContent = sources.length
    ? `Bars show the reranker score; the red tick is the gate threshold (${threshold.toFixed(2)}).`
    : "No passages were retrieved.";
  const tpl = $("#passageTpl");
  sources.forEach((s, i) => {
    const li = tpl.content.firstElementChild.cloneNode(true);
    li.dataset.n = s.n;
    li.style.animationDelay = `${i * 60}ms`;
    li.querySelector(".p-n").textContent = `[${s.n}]`;
    li.querySelector(".p-cite").textContent = s.citation;
    const title = li.querySelector(".p-title");
    title.textContent = s.clause_title;
    if (s.pinpoint) title.append(el("span", "pin", "named clause"));
    li.querySelector(".p-crumb").textContent = s.breadcrumb;
    const pre = li.querySelector("pre");
    renderText(pre, s);
    const score = s.rerank_score;
    li.querySelector(".p-score output").textContent = score == null ? "n/a" : score.toFixed(3);
    li.querySelector(".tick").style.left = `${threshold * 100}%`;
    const fill = li.querySelector(".fill");
    requestAnimationFrame(() => requestAnimationFrame(() => { fill.style.width = `${Math.max(2, (score || 0) * 100)}%`; }));
    const head = li.querySelector(".p-head");
    head.addEventListener("click", () => {
      li.classList.toggle("open");
      head.setAttribute("aria-expanded", li.classList.contains("open"));
    });
    passagesEl.append(li);
  });
}

function highlight(n, on) {
  passagesEl.querySelector(`[data-n="${n}"]`)?.classList.toggle("hl", on);
  document.querySelectorAll(".cite").forEach((c) => c.classList.toggle("on", on && c.textContent === String(n)));
}
// Writes a passage into `pre`: clause numbers it refers to become links, and
// `spans` are marked. Offsets count code points, as the server does, so the
// text is split the same way rather than indexed as UTF-16.
const passageOf = new WeakMap();
function renderText(pre, passage, spans) {
  passageOf.set(pre, passage);
  const chars = Array.from(passage.text);
  const write = (into, from, to) => {
    let at = from;
    for (const link of passage.links || []) {
      if (link.start < at || link.end > to) continue;
      into.append(chars.slice(at, link.start).join(""), clauseLink(link, chars.slice(link.start, link.end).join("")));
      at = link.end;
    }
    into.append(chars.slice(at, to).join(""));
  };
  pre.replaceChildren();
  let at = 0;
  for (const { start, end } of spans || []) {
    write(pre, at, start);
    const mark = el("mark");
    write(mark, start, end);
    pre.append(mark);
    at = end;
  }
  write(pre, at, chars.length);
  return pre.querySelector("mark");
}

// ---------- clause reader ----------
// Opens any clause the text refers to, in place. Each step is a history entry,
// so the browser's back button walks back through the clauses, and the address
// (?clause=38.331/5.3.10.3) can be shared.
const reader = $("#reader");
const readerBody = $("#readerBody");
let wanted = "";

function clauseLink(target, text) {
  const b = el("button", "xref", text);
  b.type = "button";
  b.title = `TS ${target.spec}, clause ${target.clause_id}: ${target.clause_title}`;
  b.addEventListener("click", () => goToClause(target.spec, target.clause_id));
  return b;
}

function goToClause(spec, id) {
  const url = new URL(location.href);
  url.searchParams.set("clause", `${spec}/${id}`);
  history.pushState({ steps: (history.state?.steps || 0) + 1 }, "", url);
  showClause();
}

function clauseList(title, items, spec) {
  const box = el("details", "r-list");
  box.open = items.length <= 12;
  box.append(el("summary", null, `${title} · ${items.length}`));
  const ul = el("ul");
  for (const c of items) {
    const li = el("li");
    li.append(clauseLink(c, c.spec === spec ? c.clause_id : `TS ${c.spec}, ${c.clause_id}`), el("span", null, c.clause_title));
    ul.append(li);
  }
  box.append(ul);
  return box;
}

// Shows the clause named in the address, or closes the reader if there is none.
async function showClause() {
  const [spec, ...rest] = (new URLSearchParams(location.search).get("clause") || "").split("/");
  const id = rest.join("/");                 // un-numbered clauses may have a slash in the name
  wanted = id ? `${spec}/${id}` : "";
  if (!wanted) { if (reader.open) reader.close(); return; }
  const asked = wanted;
  if (!reader.open) reader.showModal();
  $("#readerBack").hidden = (history.state?.steps || 0) < 2;
  $("#readerCite").textContent = `TS ${spec}, clause ${id}`;
  $("#readerTitle").textContent = "";
  readerBody.replaceChildren(el("div", "skeleton"), el("div", "skeleton"));
  let c;
  try {
    const res = await fetch(`/clause?${new URLSearchParams({ spec, id })}`);
    c = await res.json();
    if (!res.ok) throw new Error(typeof c.detail === "string" ? c.detail : "That is not a clause number.");
  } catch (err) {
    if (asked === wanted) readerBody.replaceChildren(el("p", "muted", err.message));
    return;
  }
  if (asked !== wanted) return;              // another clause was opened meanwhile
  $("#readerCite").textContent = c.citation;
  $("#readerTitle").textContent = c.clause_title;
  readerBody.replaceChildren();
  if (c.asked !== c.clause_id) readerBody.append(el("p", "r-note", `Clause ${c.asked} is short and is kept as part of clause ${c.clause_id}.`));
  if (!c.parts.length) readerBody.append(el("p", "r-note", "This clause is a heading. Its text is in the clauses below."));
  for (const part of c.parts) {
    const pre = el("pre");
    renderText(pre, part);
    readerBody.append(pre);
  }
  if (c.sections.length) readerBody.append(clauseList("Inside this clause", c.sections, c.spec));
  if (c.used_by.length) readerBody.append(clauseList("Referred to by", c.used_by, c.spec));
  readerBody.scrollTop = 0;
}

function closeReader() {
  const url = new URL(location.href);
  url.searchParams.delete("clause");
  history.pushState({ steps: 0 }, "", url);
  showClause();
}
$("#readerClose").addEventListener("click", closeReader);
$("#readerBack").addEventListener("click", () => history.back());
reader.addEventListener("cancel", (e) => { e.preventDefault(); closeReader(); });
reader.addEventListener("click", (e) => { if (e.target === reader) closeReader(); });
addEventListener("popstate", showClause);

function openPassage(n, spans) {
  const li = passagesEl.querySelector(`[data-n="${n}"]`);
  if (!li) return;
  li.classList.add("open", "hl");
  li.querySelector(".p-head").setAttribute("aria-expanded", "true");
  const pre = li.querySelector("pre");
  const mark = renderText(pre, passageOf.get(pre), spans);
  (mark || li).scrollIntoView({ behavior: "smooth", block: mark ? "center" : "nearest" });
  setTimeout(() => li.classList.remove("hl"), 1600);
}

function renderFoot(r) {
  foot.replaceChildren();
  const t = r.timings_ms || {};
  for (const [k, v] of Object.entries(t)) foot.append(el("span", null, `${k} ${v} ms`));
  if (r.invalid_citations?.length) foot.append(el("span", null, `dropped invalid citations ${r.invalid_citations.join(", ")}`));
  if (r.uncited_claims) foot.append(el("span", null, `${r.uncited_claims} uncited claim(s) dropped`));
  if (r.demo) foot.append(el("span", null, "demo data"));
}

// ---------- streaming ----------
async function* sse(response) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const block = buf.slice(0, i);
      buf = buf.slice(i + 2);
      let event = "message";
      const data = [];
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
      }
      if (data.length) yield { event, data: JSON.parse(data.join("\n")) };
    }
  }
}

const handlers = {
  plan(d) {
    const bits = [...d.specs.map((s) => `TS ${s}`), ...d.clauses.map((c) => `§${c}`)];
    setStep("plan", "done", bits.length ? bits.join(" ") : "free text");
    setStep("retrieved", "run");
  },
  retrieved(d) {
    threshold = d.threshold ?? threshold;
    renderPassages(d.sources);
    setStep("retrieved", "done", `${d.sources.length} passages · ${d.ms} ms`);
    setStep("gate", "run");
  },
  gate(d) {
    const best = d.top_score == null ? "n/a" : d.top_score.toFixed(2);
    if (d.refused) {
      setStep("gate", "stop", `best ${best} < ${d.threshold}`);
      skipFrom("generated");
    } else {
      setStep("gate", "done", d.pinpoint ? "named clause, exempt" : `best ${best} ≥ ${d.threshold}`);
      setStep("generated", "run");
    }
  },
  generated(d) {
    if (d.refused) {
      setStep("generated", "stop", "not answerable");
      skipFrom("verified");
      return;
    }
    setStep("generated", "done", `${d.claims.length} claims · ${d.ms} ms`);
    renderAnswerText(d.answer);
    renderClaims([], d.claims);
    if ($("#verify").checked) { setStep("verified", "run"); setVerdict("Verifying", "working"); }
    else setStep("verified", "skip", "off");
  },
  verified(d) {
    const kept = d.claims.filter((c) => c.kept).length;
    setStep("verified", d.verdict === "refused" ? "stop" : d.verdict === "partial" ? "warn done" : "done",
      `${kept}/${d.claims.length} kept · ${d.ms} ms`);
    renderClaims(d.claims, []);
  },
  done(r) {
    if (r.refused) {
      setVerdict("Refused", "refused");
      renderRefusal(r.stage, r.answer, r.refusal_reason, r.missing);
      if (r.stage === "verification") renderClaims(r.claim_checks, []);
    } else {
      renderAnswerText(r.answer);
      if (r.verdict) {
        setVerdict(r.verdict, r.verdict);
        const m = $("#meter");
        m.hidden = false;
        $("#meterVal").textContent = r.groundedness.toFixed(2);
        const fill = $("#meterFill");
        fill.style.background = r.verdict === "grounded" ? "var(--ok)" : "var(--warn)";
        requestAnimationFrame(() => { fill.style.width = `${Math.round(r.groundedness * 100)}%`; });
      } else {
        setVerdict("Unverified", "");
      }
    }
    renderFoot(r);
  },
  error(d) {
    setVerdict("Error", "refused");
    body.replaceChildren(el("p", "muted", d.message || "Something went wrong."));
  },
};

async function ask() {
  const question = q.value.trim();
  if (question.length < 3) { q.focus(); return; }
  controller?.abort();
  controller = new AbortController();

  results.hidden = false;
  $("#meter").hidden = true;
  $("#meterFill").style.width = "0";
  setVerdict("Working", "working");
  skeleton();
  claimsEl.replaceChildren();
  foot.replaceChildren();
  passagesEl.replaceChildren();
  $("#evCount").textContent = "";
  $("#evNote").textContent = "Searching dense and keyword indexes…";
  resetRail();
  goBtn.disabled = true;

  try {
    const res = await fetch("/ask/stream", {
      method: "POST",
      headers: { "content-type": "application/json", accept: "text/event-stream" },
      body: JSON.stringify({ question, top_k: Number($("#topk").value), verify: $("#verify").checked }),
      signal: controller.signal,
    });
    if (!res.ok) {
      const detail = await res.json().catch(() => ({}));
      throw new Error(typeof detail.detail === "string" ? detail.detail : `HTTP ${res.status}`);
    }
    for await (const { event, data } of sse(res)) handlers[event]?.(data);
  } catch (err) {
    if (err.name !== "AbortError") handlers.error({ message: err.message });
  } finally {
    goBtn.disabled = false;
  }
}

// Deep links: /?q=...
const initial = new URLSearchParams(location.search).get("q");
if (initial) { q.value = initial; ask(); }
showClause();
