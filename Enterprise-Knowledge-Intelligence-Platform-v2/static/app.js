// DocIntel frontend: plain JavaScript, no build step. Talks to the FastAPI backend under /api.

const $ = (sel) => document.querySelector(sel);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmtMs = (ms) => (ms == null ? "–" : ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`);
const pct = (v) => (v == null ? "–" : `${(v * 100).toFixed(1)}%`);
const shortName = (n) => { const b = n.replace(/\.pdf$/i, "").replace(/[_-]+/g, " "); return b.length > 24 ? b.slice(0, 23) + "…" : b; };

const state = { docs: [], filter: new Set(), turns: [], selected: null, busy: false, health: null };

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch { /* not json */ }
    throw new Error(detail);
  }
  return res.json();
}

// ------------------------------------------------------------------ markdown (small and safe)
function inline(text, turn) {
  let h = esc(text);
  h = h.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/`([^`]+)`/g, "<code>$1</code>");
  if (turn) {
    h = h.replace(/\[(S\d+(?:\s*[,;]\s*S\d+)*)\]/g, (_, ids) => ids.split(/\s*[,;]\s*/).map((sid) => {
      const ev = (turn.evidence || []).find((e) => e.sid === sid);
      const label = ev ? `${esc(shortName(ev.doc_name))} · p.${ev.page}` : sid;
      return `<button class="cite" data-turn="${turn.id}" data-sid="${sid}" title="${ev ? esc(ev.doc_name) + ", page " + ev.page : "unknown source"}">${label}</button>`;
    }).join(""));
  }
  return h;
}

function tableHtml(lines) {
  const rows = lines.filter((l) => !/^\|\s*-{2,}/.test(l)).map((l) => l.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim()));
  if (!rows.length) return "";
  const [head, ...body] = rows;
  return `<table class="md-table"><thead><tr>${head.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>${
    body.map((r) => `<tr>${r.map((c) => `<td>${esc(c)}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
}

function markdown(text, turn) {
  const lines = text.split("\n");
  let html = "", list = null, para = [], table = [];
  const flushPara = () => { if (para.length) { html += `<p>${inline(para.join(" "), turn)}</p>`; para = []; } };
  const flushList = () => { if (list) { html += `</${list}>`; list = null; } };
  const flushTable = () => { if (table.length) { html += tableHtml(table); table = []; } };
  for (const raw of lines) {
    const line = raw.trim();
    if (line.startsWith("|")) { flushPara(); flushList(); table.push(line); continue; }
    flushTable();
    const ul = line.match(/^[-*•]\s+(.*)/), ol = line.match(/^\d+[.)]\s+(.*)/);
    if (ul || ol) {
      flushPara();
      const type = ul ? "ul" : "ol";
      if (list !== type) { flushList(); html += `<${type}>`; list = type; }
      html += `<li>${inline((ul || ol)[1], turn)}</li>`;
    } else if (!line) { flushPara(); flushList(); }
    else if (/^#{1,4}\s/.test(line)) { flushPara(); flushList(); html += `<p><strong>${inline(line.replace(/^#+\s/, ""), turn)}</strong></p>`; }
    else { flushList(); para.push(line); }
  }
  flushPara(); flushList(); flushTable();
  return html;
}

const chunkHtml = (text) => (text.includes("\n|") || text.startsWith("|")) ? markdown(text) : esc(text);

// ------------------------------------------------------------------ tabs, status
document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
function showTab(name) {
  document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("hidden", v.id !== `tab-${name}`));
  if (name === "documents") renderDocTable();
}

async function pollHealth() {
  try {
    const h = await api("/api/health");
    state.health = h;
    const ready = h.status === "ready", failed = h.status.startsWith("failed");
    const dot = $("#status .dot");
    dot.className = "dot " + (failed ? "bad" : !ready ? "busy" : h.llm.ok ? "ok" : "warn");
    $("#status-text").textContent = failed ? "error" : !ready ? h.status : h.llm.ok ? h.llm_model : "LLM offline";
    $("#status").title = h.llm.detail || "";
    const banner = $("#banner");
    banner.className = "banner";
    if (failed) { banner.classList.add("bad"); banner.textContent = `The server could not start: ${h.status.slice(8, 300)}. Check the terminal running uvicorn.`; }
    else if (!ready) banner.textContent = `Starting up: ${h.status}… The first start downloads the retrieval models (~1.5 GB) and indexes the sample PDFs.`;
    else if (!h.llm.ok) { banner.classList.add("warn"); banner.textContent = `Ollama is not ready (${h.llm.detail}). Start Ollama and run: ollama pull ${h.llm_model}. Search and evidence still work.`; }
    else banner.classList.add("hidden");
    if (ready || h.documents) await loadDocs();
    setTimeout(pollHealth, ready ? 20000 : 2000);
  } catch {
    $("#status-text").textContent = "server offline";
    $("#status .dot").className = "dot bad";
    setTimeout(pollHealth, 3000);
  }
}

// ------------------------------------------------------------------ documents
async function loadDocs() {
  try { state.docs = await api("/api/documents"); } catch { return; }
  renderDocFilter();
  if (!$("#tab-documents").classList.contains("hidden")) renderDocTable();
}

function renderDocFilter() {
  const all = `<label class="doc-check"><input type="checkbox" data-all ${state.filter.size ? "" : "checked"}><span>All documents <small>(${state.docs.length})</small></span></label>`;
  $("#doc-filter").innerHTML = all + state.docs.map((d) => `
    <label class="doc-check"><input type="checkbox" data-id="${d.doc_id}" ${state.filter.has(d.doc_id) ? "checked" : ""}>
      <span><span class="name">${esc(d.name)}</span><small>${d.pages} pages · ${d.chunks} chunks</small></span></label>`).join("");
  $("#doc-filter").querySelectorAll("input").forEach((cb) => cb.addEventListener("change", () => {
    if (cb.dataset.all !== undefined) state.filter.clear();
    else cb.checked ? state.filter.add(cb.dataset.id) : state.filter.delete(cb.dataset.id);
    renderDocFilter();
  }));
}

const typeBadge = (t) => `<span class="badge b-${t}">${t}</span>`;

function renderDocTable() {
  const pages = state.docs.reduce((a, d) => a + d.pages, 0), chunks = state.docs.reduce((a, d) => a + d.chunks, 0);
  $("#doc-summary").textContent = `${state.docs.length} documents · ${pages} pages · ${chunks} indexed chunks`;
  $("#doc-table tbody").innerHTML = state.docs.map((d) => `
    <tr><td><strong>${esc(d.name)}</strong>${d.warnings.map((w) => `<div class="warn">${esc(w)}</div>`).join("")}</td>
      <td class="num">${d.pages}</td>
      <td>${Object.entries(d.content_types).map(([t, n]) => `${typeBadge(t)} <small class="muted">${n}</small>`).join(" ")}</td>
      <td class="num muted" title="${esc(Object.entries(d.stage_seconds || {}).filter(([k]) => k.endsWith("_s")).map(([k, v]) => `${k.slice(0, -2).replace(/_/g, " ")}: ${v} s`).join("\n"))}">${d.ingest_seconds.toFixed(1)} s</td>
      <td style="white-space:nowrap">
        <button class="btn" data-chunks="${d.doc_id}">Chunks</button>
        <a class="btn" href="/api/documents/${d.doc_id}/file" target="_blank" style="text-decoration:none">PDF</a>
        <button class="btn danger" data-del="${d.doc_id}">Delete</button></td></tr>`).join("")
    || `<tr><td colspan="5" class="muted" style="text-align:center;padding:30px">No documents yet. Upload a PDF above.</td></tr>`;
  document.querySelectorAll("[data-chunks]").forEach((b) => b.addEventListener("click", () => showChunks(b.dataset.chunks)));
  document.querySelectorAll("[data-del]").forEach((b) => b.addEventListener("click", async () => {
    const d = state.docs.find((x) => x.doc_id === b.dataset.del);
    if (!confirm(`Remove ${d.name} from the index?`)) return;
    await api(`/api/documents/${d.doc_id}`, { method: "DELETE" });
    state.filter.delete(d.doc_id);
    loadDocs();
  }));
}

async function showChunks(docId) {
  const d = state.docs.find((x) => x.doc_id === docId);
  openModal(`Chunks · ${esc(d.name)}`, `<p class="muted">This is exactly what the search runs over. Click a chunk to see it on its page.</p><div id="chunk-list">Loading…</div>`);
  const chunks = await api(`/api/documents/${docId}/chunks`);
  $("#chunk-list").innerHTML = chunks.map((c) => `
    <div class="ev" data-page="${c.page}" data-chunk="${esc(c.id)}">
      <div class="ev-head">${typeBadge(c.content_type)}<strong>page ${c.page}</strong>${c.section ? `<span class="muted">§ ${esc(c.section)}</span>` : ""}</div>
      <div class="ev-text" style="max-height:none">${chunkHtml(c.text)}</div></div>`).join("");
  $("#chunk-list").querySelectorAll(".ev").forEach((el) => el.addEventListener("click", () =>
    showPage(docId, d.name, +el.dataset.page, el.dataset.chunk, d.pages)));
}

function setupDropzone(zone, jobsEl) {
  const input = zone.querySelector("input");
  input.addEventListener("change", () => { upload(input.files, jobsEl); input.value = ""; });
  zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("drag"); });
  zone.addEventListener("dragleave", () => zone.classList.remove("drag"));
  zone.addEventListener("drop", (e) => { e.preventDefault(); zone.classList.remove("drag"); upload(e.dataTransfer.files, jobsEl); });
}

async function upload(fileList, jobsEl) {
  const files = [...fileList].filter((f) => f.name.toLowerCase().endsWith(".pdf"));
  if (!files.length) return alert("Please choose PDF files.");
  const form = new FormData();
  files.forEach((f) => form.append("files", f));
  try {
    const { jobs } = await api("/api/documents", { method: "POST", body: form });
    jobs.forEach((id, i) => {
      const li = document.createElement("li");
      li.innerHTML = `<div class="job-head"><span class="spinner"></span><strong>${esc(files[i].name)}</strong>
        <span class="pct muted"></span></div>
        <div class="bar"><div class="fill" style="width:2%"></div></div><div class="job-msg muted">Uploading…</div>`;
      jobsEl.appendChild(li);
      const tick = async () => {
        const j = await api(`/api/jobs/${id}`).catch(() => null);
        if (!j) return setTimeout(tick, 1000);
        const pct = Math.round((j.progress || 0) * 100);
        li.querySelector(".fill").style.width = `${Math.max(pct, 2)}%`;
        li.querySelector(".pct").textContent = j.status === "running" ? `${pct}%` : "";
        li.querySelector(".job-msg").textContent = j.status === "error" ? j.error : j.message;
        if (j.status === "done") jobReady(li, j.doc, j.skipped);
        else if (j.status === "error") {
          li.classList.add("failed");
          li.querySelector(".spinner").outerHTML = "<span class='bad'>✕</span>";
          li.querySelector(".job-msg").textContent = `${j.error} · nothing was added; you can upload the file again.`;
        }
        else setTimeout(tick, 700);
      };
      tick();
    });
  } catch (e) { alert(e.message); }
}

function jobReady(li, doc, skipped) {
  li.classList.add("ready");
  li.querySelector(".spinner").outerHTML = "<span class='good'>✓</span>";
  const st = doc.stage_seconds || {};
  const where = skipped ? "already indexed, nothing redone"
    : `${doc.pages} pages, ${doc.chunks} chunks in ${doc.ingest_seconds.toFixed(0)} s` +
      (st.embedding_s != null ? ` (reading ${st.extract_total_s.toFixed(1)} s, embedding ${st.embedding_s.toFixed(1)} s)` : "");
  li.querySelector(".job-msg").innerHTML = `<b>Ready to ask</b> · ${where}
    <button class="btn primary ask-it">Ask about this PDF →</button>`;
  li.querySelector(".ask-it").addEventListener("click", () => {
    state.filter = new Set([doc.doc_id]);       // search only this document
    renderDocFilter();
    showTab("ask");
    $("#question").focus();
    li.remove();
  });
  loadDocs();
}

// ------------------------------------------------------------------ page viewer
function showPage(docId, docName, page, chunkId, pages) {
  const render = (p) => {
    const hl = p === page && chunkId ? `?chunk_id=${encodeURIComponent(chunkId)}` : "";
    openModal(`${esc(docName)} · page ${p}`, `
      <div class="row between" style="margin-bottom:10px">
        <div class="row"><button class="btn" id="pg-prev" ${p <= 1 ? "disabled" : ""}>‹ Prev</button>
          <button class="btn" id="pg-next" ${pages && p >= pages ? "disabled" : ""}>Next ›</button></div>
        ${hl ? `<span class="warn" style="font-size:12px">The highlighted box is the evidence used in the answer.</span>` : ""}
        <a class="btn" href="/api/documents/${docId}/file#page=${p}" target="_blank" style="text-decoration:none">Open PDF</a>
      </div>
      <img class="page-img" src="/api/documents/${docId}/pages/${p}/image${hl}" alt="page ${p}">`);
    $("#pg-prev").onclick = () => render(p - 1);
    $("#pg-next").onclick = () => render(p + 1);
  };
  render(page);
}

function openModal(title, body) { $("#modal-title").innerHTML = title; $("#modal-body").innerHTML = body; $("#modal").classList.remove("hidden"); }
function closeModal() { $("#modal").classList.add("hidden"); }
$("#modal-close").onclick = closeModal;
$("#modal").addEventListener("click", (e) => { if (e.target.id === "modal") closeModal(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeModal(); });

// ------------------------------------------------------------------ asking
const EXAMPLES = [
  ["Table", "What is the notice period for a Senior Manager (M2)?"],
  ["Chart", "According to the chart, how much was spent on hotels in FY2024?"],
  ["Calculation", "By what percentage did Q4 revenue grow from FY2023 to FY2024?"],
  ["Conflict", "What is the daily meal allowance for business travel?"],
  ["Scanned page", "How often must passwords be changed?"],
  ["Not in the documents", "What is the company's stock option vesting schedule?"],
];
$("#examples").innerHTML = EXAMPLES.map(([l, q]) => `<button class="example" data-q="${esc(q)}"><span class="label">${l}</span>${esc(q)}</button>`).join("");
$("#examples").querySelectorAll(".example").forEach((b) => b.addEventListener("click", () => ask(b.dataset.q)));

const STAGES = { retrieving: "Searching (BM25 + vectors + reranker)…", calculating: "Extracting numbers and computing in Python…", generating: "Writing a grounded answer…" };

$("#composer").addEventListener("submit", (e) => { e.preventDefault(); ask($("#question").value); });
$("#question").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask($("#question").value); } });

async function ask(q) {
  const question = q.trim();
  if (!question || state.busy) return;
  $("#question").value = "";
  $("#empty")?.remove();
  const turn = { id: Date.now(), question, text: "", stage: "retrieving", evidence: null, calculation: null, conflicts: [], final: null, error: "" };
  state.turns.push(turn);
  state.selected = turn.id;
  const el = document.createElement("div");
  el.className = "turn";
  el.id = `turn-${turn.id}`;
  $("#messages").appendChild(el);
  state.busy = true;
  $("#ask-btn").disabled = true;
  renderTurn(turn);
  try {
    const res = await fetch("/api/ask/stream", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, doc_ids: state.filter.size ? [...state.filter] : null }),
    });
    if (!res.ok) { let d = res.statusText; try { d = (await res.json()).detail; } catch {} throw new Error(d); }
    const reader = res.body.getReader(), decoder = new TextDecoder();
    let buf = "", last = 0;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const line = buf.slice(0, i).split("\n").find((l) => l.startsWith("data: "));
        buf = buf.slice(i + 2);
        if (!line) continue;
        const ev = JSON.parse(line.slice(6));
        if (ev.type === "status") turn.stage = ev.stage;
        else if (ev.type === "evidence") { turn.evidence = ev.items; renderEvidence(); }
        else if (ev.type === "token") { turn.text += ev.text; turn.stage = "generating"; }
        else if (ev.type === "calculation") turn.calculation = ev;
        else if (ev.type === "conflicts") turn.conflicts = ev.items;
        else if (ev.type === "final") { turn.final = ev; turn.text = ev.answer; turn.stage = ""; }
        else if (ev.type === "error") { turn.error = ev.message; turn.stage = ""; }
        if (ev.type !== "token" || performance.now() - last > 60) { renderTurn(turn); last = performance.now(); }
      }
    }
  } catch (e) {
    turn.error = e.message;
  }
  turn.stage = "";
  renderTurn(turn);
  renderEvidence();
  state.busy = false;
  $("#ask-btn").disabled = false;
}

function badges(f) {
  const b = [];
  if (f.abstained) b.push(`<span class="badge" title="${esc(f.abstain_reason)}">Abstained: not enough evidence</span>`);
  else if (!f.error) {
    const ok = f.citations.length && !f.checks.invalid_citations.length;
    b.push(ok ? `<span class="badge b-ok">✓ Cited · ${f.citations.length} source${f.citations.length > 1 ? "s" : ""}</span>` : `<span class="badge b-warn">Weak citations</span>`);
  }
  if (f.conflicts.length) b.push(`<span class="badge b-conflict">Sources disagree</span>`);
  if (f.calculation) b.push(f.calculation.all_verified ? `<span class="badge b-calc">Calculation verified</span>` : `<span class="badge b-warn">Calculation: unverified operand</span>`);
  if (f.checks.unsupported_numbers.length) b.push(`<span class="badge b-bad" title="Not found in the cited sources">Unverified numbers: ${f.checks.unsupported_numbers.join(", ")}</span>`);
  if (f.cached) b.push(`<span class="badge">Cached</span>`);
  return b.join(" ");
}

function renderTurn(t) {
  const el = $(`#turn-${t.id}`);
  let a = "";
  if (t.stage && !t.text) a += `<div class="stage"><span class="spinner"></span>${STAGES[t.stage] || "Working…"}</div>`;
  if (t.calculation) {
    const c = t.calculation;
    a += `<div class="box calc"><h4>Computed in Python, not by the LLM</h4>
      <div class="mono">${esc(c.display)} = <strong>${esc(c.result_display)} ${esc(c.unit)}</strong></div>
      ${c.operands.map((o) => `<div>${o.verified ? "<span class='good'>✓</span>" : "<span class='warn'>!</span>"} <span class="mono">${esc(o.name)}</span> = ${o.value} ${esc(o.unit)} <button class="cite" data-turn="${t.id}" data-sid="${esc(o.source)}">${esc(o.source)}</button></div>`).join("")}</div>`;
  }
  if (t.conflicts.length) {
    a += `<div class="box conflict"><h4>Sources disagree</h4>${t.conflicts.map((c) => `
      <div class="row"><button class="cite" data-turn="${t.id}" data-sid="${c.a_sid}"><strong>${esc(c.a_value)}</strong> · ${esc(c.a_ref)}</button> vs
      <button class="cite" data-turn="${t.id}" data-sid="${c.b_sid}"><strong>${esc(c.b_value)}</strong> · ${esc(c.b_ref)}</button></div>`).join("")}</div>`;
  }
  if (t.text) a += `<div class="answer ${t.final ? "" : "streaming"}">${markdown(t.text, t)}</div>`;
  if (t.error) a += `<div class="box" style="background:var(--red-soft);color:var(--red)">${esc(t.error)}</div>`;
  if (t.final) {
    const tm = t.final.timings;
    a += `<div class="meta"><div class="row">${badges(t.final)}</div>
      <div class="timings">${[["retrieval", tm.retrieval_ms], ["rerank", tm.rerank_ms], ["LLM reading", tm.llm_first_token_ms], ["first token", tm.time_to_first_token_ms], ["total", tm.total_ms]]
        .filter(([, v]) => v != null).map(([k, v]) => `<span>${k} <b>${fmtMs(v)}</b></span>`).join("")}
        ${t.final.model ? `<span>model ${esc(t.final.model)}</span>` : ""}</div></div>`;
  }
  el.innerHTML = `<div class="q">${esc(t.question)}</div><div class="a ${state.selected === t.id ? "selected" : ""}">${a}</div>`;
  el.querySelector(".a").onclick = () => { state.selected = t.id; document.querySelectorAll(".a").forEach((x) => x.classList.remove("selected")); el.querySelector(".a").classList.add("selected"); renderEvidence(); };
  el.querySelectorAll(".cite").forEach((b) => b.addEventListener("click", (e) => { e.stopPropagation(); openSid(t, b.dataset.sid); }));
  const box = $("#messages");
  if (box.scrollHeight - box.scrollTop - box.clientHeight < 200) box.scrollTop = box.scrollHeight;
}

function openSid(turn, sid) {
  const ev = (turn.evidence || []).find((e) => e.sid === sid);
  if (!ev) return;
  const d = state.docs.find((x) => x.doc_id === ev.doc_id);
  showPage(ev.doc_id, ev.doc_name, ev.page, ev.id, d?.pages);
}

function renderEvidence() {
  const t = state.turns.find((x) => x.id === state.selected);
  if (!t || !t.evidence) return;
  const cited = new Set((t.final?.citations || []).map((c) => c.sid));
  $("#evidence").innerHTML = t.evidence.length ? t.evidence.map((e, i) => {
    const score = e.rerank_score;
    const color = score >= 0.5 ? "#10b981" : score >= 0.15 ? "#f59e0b" : "#ef4444";
    return `<button class="ev ${cited.has(e.sid) ? "cited" : ""} ${e.in_context ? "" : "out"}" data-i="${i}">
      <div class="ev-head"><span class="muted">#${i + 1}</span>${e.sid ? `<span class="badge ${cited.has(e.sid) ? "b-sid" : ""}">${e.sid}${cited.has(e.sid) ? " · cited" : ""}</span>` : ""}
        ${typeBadge(e.content_type)}<strong>${esc(e.doc_name)}</strong><span class="muted">p.${e.page}</span></div>
      ${e.section ? `<div class="muted" style="font-size:11px">§ ${esc(e.section)}</div>` : ""}
      <div class="ev-text">${chunkHtml(e.text)}</div>
      <div class="ev-scores">${score != null ? `<span class="bar"><span style="width:${Math.min(100, score * 100)}%;background:${color}"></span></span> ${score.toFixed(2)}` : ""}
        <span>BM25 ${e.bm25_rank ? "#" + e.bm25_rank : "–"}</span><span>Vector ${e.dense_rank ? "#" + e.dense_rank : "–"}</span>
        ${e.in_context ? "" : "<em>not sent to model</em>"}</div></button>`;
  }).join("") : `<p class="muted pad">No evidence was retrieved.</p>`;
  $("#evidence").querySelectorAll(".ev").forEach((b) => b.addEventListener("click", () => {
    const e = t.evidence[+b.dataset.i];
    const d = state.docs.find((x) => x.doc_id === e.doc_id);
    showPage(e.doc_id, e.doc_name, e.page, e.id, d?.pages);
  }));
}

// ------------------------------------------------------------------ start
setupDropzone($("#drop-small"), $("#jobs-small"));
setupDropzone($("#drop-big"), $("#jobs-big"));
pollHealth();
