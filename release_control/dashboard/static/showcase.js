"use strict";
const API = "/api/showcase";
const STAGES = ["INGEST", "PRELABEL", "ROUTE", "HUMAN REVIEW", "QUALITY GATE", "RELEASE", "RECOVERY"];
const $ = (id) => document.getElementById(id);
let S = {};                 // state from server
let view = "home";          // screen only (navigation, not backend)
const SCREENS = ["home", "review", "gate", "trace"];
let mode = "raw", frame = null, busy = false;
let cache = { cards: null, sync: null, gate: null, trace: null, restore: null, evidence: null };

function el(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "class") e.className = v; else if (k === "text") e.textContent = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v); else if (v != null) e.setAttribute(k, v);
  }
  for (const k of kids.flat()) if (k != null) e.append(k.nodeType ? k : document.createTextNode(String(k)));
  return e;
}
const val = (v) => (v === undefined || v === null || v === "" ? "—" : typeof v === "object" ? JSON.stringify(v) : String(v));
const say = (t, err) => { const m = $("msg"); m.textContent = t || ""; m.className = err ? "err" : ""; };

async function api(path, method) {
  const r = await fetch(API + path, { method: method || "GET" });
  let body = null;
  try { body = await r.json(); } catch (_) { /* not json */ }
  if (!r.ok) throw new Error((body && (body.detail || body.error)) || ("HTTP " + r.status));
  return body;
}

// metrics: read from server state only; absent -> "—"
function pick(...paths) {
  for (const p of paths) {
    let v = S;
    for (const k of p.split(".")) v = v == null ? undefined : v[k];
    if (v !== undefined && v !== null) return v;
  }
  return undefined;
}
function stageIndex() {
  const s = String(S.last_completed_stage || "").toUpperCase().replace(/[_-]/g, " ");
  return STAGES.findIndex((x) => x === s || x.replace(" ", "") === s.replace(" ", ""));
}

function renderTop() {
  $("t-mission").textContent = val(S.session_id);
  $("t-dataset").textContent = val(S.dataset_source);
  const t = S.local_cvat_task_id;
  $("t-cvat").textContent = t ? `task ${t} / job ${val(S.local_cvat_job_id)}` : "chưa kết nối";
  $("t-model").textContent = val(S.model_version);
  const au = pick("audit.status", "audit_status", "artifacts.audit_status");
  $("t-audit").textContent = val(au);
  const m = $("mode"); const em = S.execution_mode || "—";
  m.textContent = em; m.className = "mode " + em;
  const link = $("open-cvat");
  const url = pick("cvat_url", "artifacts.cvat_url") || (t ? `http://localhost:8080/tasks/${t}` + (S.local_cvat_job_id ? `/jobs/${S.local_cvat_job_id}` : "") : null);
  if (url) link.href = url; else link.removeAttribute("href");
}

function stageDetail(i) {
  const d = pick("stages." + STAGES[i], "stage_detail." + STAGES[i]);
  return d == null ? "" : typeof d === "string" ? d : (d.reason || d.summary || JSON.stringify(d));
}
function renderPipeline() {
  const ol = $("pipeline"); ol.replaceChildren();
  const done = stageIndex();
  const blocked = pick("blocked_stage"); const bReason = pick("blocked_reason", "gate.reason");
  STAGES.forEach((n, i) => {
    let cls = i <= done ? "done" : i === done + 1 ? "current" : "";
    let note = stageDetail(i);
    if (blocked && String(blocked).toUpperCase() === n) { cls = "blocked"; note = "CHẶN: " + val(bReason); }
    ol.append(el("li", { class: cls }, n, el("small", { text: note })));
  });
}

function renderMetrics() {
  const rows = [
    ["Frames", pick("metrics.frames", "image_count")],
    ["Objects", pick("metrics.objects", "artifacts.objects")],
    ["Flagged", pick("metrics.flagged", "artifacts.flagged")],
    ["Human review", pick("metrics.human_review_completion", "artifacts.human_review_completion")],
    ["Validation", pick("metrics.validation_status", "artifacts.validation_status")],
    ["Release version", pick("metrics.release_version", "artifacts.release_version")],
    ["Verified audit events", pick("metrics.verified_audit_events", "audit.verified_events")],
    ["Snapshot digest", S.snapshot_digest ? String(S.snapshot_digest).slice(0, 16) + "…" : undefined],
  ];
  const dl = $("metrics"); dl.replaceChildren();
  rows.forEach(([k, v], i) => { dl.append(el("dt", { text: k }), el("dd", { class: i === 7 ? "sm" : "" , text: val(v) })); });
}

function renderTimeline() {
  const ul = $("events"); ul.replaceChildren();
  const ev = (S.event_log || []).slice(-30).reverse();
  if (!ev.length) ul.append(el("li", { text: "Chưa có sự kiện." }));
  ev.forEach((e) => ul.append(el("li", {}, el("span", { class: "ts", text: val(e.ts) }), ` ${val(e.stage)} · ${val(e.event)} · ${val(e.detail)}`)));
}

function renderFrames() {
  const f = $("frames"); f.replaceChildren();
  const n = Number(S.image_count || 0);
  for (let i = 0; i < n; i++) f.append(el("button", { class: i === frame ? "on" : "", text: i, onclick: () => { frame = i; renderCam(); renderFrames(); } }));
}
function renderCam() {
  const img = $("cam");
  if (frame == null || !S.image_count) { img.hidden = true; $("camempty").hidden = false; return; }
  img.onerror = () => { img.hidden = true; $("camempty").hidden = false; $("camempty").textContent = `Frame ${frame} (${mode}) chưa có ảnh từ server.`; };
  img.onload = () => { img.hidden = false; $("camempty").hidden = true; };
  img.src = `${API}/image/${frame}?mode=${mode}&t=${Date.now()}`;
}

function explain() {
  const stg = S.last_completed_stage;
  const g = cache.gate, r = cache.restore, sy = cache.sync;
  let what = "—", why = "—", proof = "—";
  if (!S.session_id) { what = "Chưa có phiên nào."; why = "Bắt đầu mission để có dữ liệu thật."; proof = "—"; }
  else {
    what = `Phiên ${S.session_id}: ${val(S.image_count)} frame, giai đoạn hoàn tất gần nhất: ${val(stg)}.`;
    if (sy && sy.changed) what = `${sy.changed.length} frame được người sửa so với AI (${val(sy.unchanged_count)} frame giữ nguyên).`;
    if (g && g.available) { what = `Quality gate: quy tắc ${val(g.rule)} trên frame ${val(g.frame)} → ${val(g.decision)}.`; why = val(g.reason); proof = val(g.evidence_source); }
    else if (r && r.available) { what = `Restore: digest ${r.match ? "KHỚP" : "KHÔNG khớp"} bản gốc.`; why = "Chứng minh dữ liệu khôi phục đúng từng byte."; proof = `${val(r.original_digest)} vs ${val(r.restored_digest)}`; }
    else {
      why = sy ? "Chỉnh sửa của người được ghi lại với nguồn gốc AI→HUMAN, không bị mất khi release." : "Mỗi bước ghi sự kiện có timestamp từ server để truy vết.";
      const last = (S.event_log || []).slice(-1)[0];
      proof = last ? `${val(last.ts)} · ${val(last.event)}` : "—";
    }
  }
  $("ex-what").textContent = what; $("ex-why").textContent = why; $("ex-proof").textContent = proof;
}

function renderStageView() {
  const box = $("stage-view"); box.replaceChildren();
  if (view === "review") return box.append(reviewView());
  if (view === "gate") return box.append(gateView());
  if (view === "trace") return box.append(traceView());
  box.append(el("p", { text: S.session_id ? "Chọn một nút bên dưới để chạy bước tiếp theo." : "Bấm START NEW MISSION để bắt đầu phiên thật." }));
}

function reviewView() {
  const w = el("div");
  const cards = cache.cards;
  if (!cards) { w.append(el("p", { text: "Chưa tải thẻ ưu tiên." })); return w; }
  const row = el("div", { class: "cards" });
  cards.forEach((c) => {
    row.append(el("div", { class: "card" },
      el("img", { src: c.thumb_url || `${API}/image/${c.frame}?mode=ai`, alt: "frame " + c.frame }),
      el("div", {}, `Frame ${c.frame} · `, el("span", { class: "risk", text: "risk " + val(c.risk) })),
      el("div", { text: "Lý do: " + (Array.isArray(c.reasons) ? c.reasons.join("; ") : val(c.reasons)) }),
      el("div", { text: "Confidence: " + val(c.confidence) + " · " + val(c.review_status) }),
      c.cvat_frame_url ? el("a", { href: c.cvat_frame_url, target: "_blank", rel: "noopener", text: "REVIEW IN CVAT" }) : el("small", { text: "Chưa có link CVAT" })));
  });
  w.append(row, el("p", {}, el("button", { text: "SYNC HUMAN CORRECTIONS", onclick: () => run("sync") })));
  const sy = cache.sync;
  if (sy) {
    const t = el("table", {}, el("tr", {}, el("th", { text: "Frame" }), el("th", { text: "Before (AI)" }), el("th", { text: "After (người)" }), el("th", { text: "Provenance" })));
    (sy.changed || []).forEach((c) => t.append(el("tr", {}, el("td", { text: val(c.frame) }), el("td", { text: val(c.before) }), el("td", { text: val(c.after) }), el("td", { text: val(c.provenance) }))));
    w.append(el("p", { text: `Thay đổi: ${(sy.changed || []).length} · không đổi: ${val(sy.unchanged_count)}` }), t);
  }
  return w;
}

function gateView() {
  const g = cache.gate; const w = el("div");
  if (!g) { w.append(el("p", { text: "Chưa chạy TEST QUALITY GATE." })); return w; }
  const ev = cache.evidence && cache.evidence.gate || g;
  if (ev.available === false) { w.append(el("p", { class: "err-t", text: ev.reason })); return w; }
  w.append(el("div", { class: "pair" },
    el("figure", {}, ev.original_png_url ? el("img", { src: ev.original_png_url }) : el("p", { text: "Không có ảnh gốc" }), el("figcaption", { text: "Original" })),
    el("figure", {}, ev.corrupted_png_url ? el("img", { src: ev.corrupted_png_url }) : el("p", { text: "Không có ảnh lỗi" }), el("figcaption", { text: "Corrupted (bản sao local)" }))));
  const rows = ev.rows || [ev];
  const t = el("table", {}, el("tr", {}, ...["Rule", "Frame", "Expected", "Observed", "Evidence source", "Decision", "Reason"].map((h) => el("th", { text: h }))));
  rows.forEach((r) => t.append(el("tr", {}, ...[r.rule, r.frame, r.expected, r.observed, r.evidence_source, r.decision, r.reason].map((v) => el("td", { text: val(v) })))));
  w.append(t); return w;
}

function traceView() {
  const w = el("div"); const tr = cache.trace;
  if (!tr) { w.append(el("p", { text: "Chưa chạy TRACE & RECOVER." })); return w; }
  const chain = tr.chain || tr.nodes || ["CVAT Job", "Snapshot", "Release", "Training Run", "Model"].map((n) => ({ name: n }));
  const detail = el("pre", { text: "Bấm một node để xem chi tiết." });
  const g = el("div", { class: "graph" });
  chain.forEach((n, i) => {
    const name = typeof n === "string" ? n : n.name || n.type;
    const node = el("div", { class: "node", text: name, onclick: () => { g.querySelectorAll(".node").forEach((x) => x.classList.remove("on")); node.classList.add("on"); detail.textContent = JSON.stringify(n, null, 2); } });
    if (i) g.append(el("span", { class: "arrow", text: "→" }));
    g.append(node);
  });
  w.append(g);
  if (tr.simulated || tr.execution_mode === "SIMULATED") w.append(el("div", { class: "simbanner", text: "SIMULATED — DEMONSTRATION ONLY" }));
  w.append(detail);
  w.append(el("p", {}, el("button", { text: "RESTORE SNAPSHOT", onclick: () => run("restore") })));
  const r = cache.restore;
  if (r) {
    if (r.available === false) w.append(el("p", { class: "err-t", text: r.reason }));
    else w.append(el("div", { class: "ba" }, el("div", {}, el("b", { text: "BEFORE" }), el("pre", { text: val(r.before) })), el("div", {}, el("b", { text: "AFTER" }), el("pre", { text: val(r.after) }))),
      el("p", { class: r.match ? "ok-t" : "err-t", text: `Digest ${r.match ? "KHỚP" : "KHÔNG KHỚP"}: ${val(r.original_digest)} / ${val(r.restored_digest)}` }));
  }
  return w;
}

function renderAll() { renderTop(); renderPipeline(); renderMetrics(); renderTimeline(); renderFrames(); renderStageView(); explain(); }

async function refresh() {
  try { S = await api("/state"); } catch (e) { S = {}; say("Không đọc được state: " + e.message, true); }
  if (frame == null && S.image_count) frame = 0;
  renderAll(); renderCam();
}

async function run(act) {
  if (busy) return; busy = true;
  document.querySelectorAll("button").forEach((b) => (b.disabled = true));
  try {
    if (act === "start") { await api("/mission/start", "POST"); cache = { cards: null, sync: null, gate: null, trace: null, restore: null, evidence: null }; view = "home"; frame = 0; say("Đã khởi tạo mission."); }
    else if (act === "annotate") { await api("/ai/annotate", "POST"); mode = "ai"; say("AI prelabel đã chạy."); }
    else if (act === "review") { cache.cards = (await api("/review/cards")).cards; view = "review"; say(`${cache.cards.length} thẻ ưu tiên.`); }
    else if (act === "sync") { cache.sync = await api("/review/sync", "POST"); view = "review"; mode = "diff"; say("Đã đồng bộ chỉnh sửa của người."); }
    else if (act === "gate") { cache.gate = await api("/gate/test", "POST"); try { cache.evidence = await api("/evidence"); } catch (_) { /* optional */ } view = "gate"; say("Đã chạy quality gate."); }
    else if (act === "trace") { cache.trace = await api("/trace", "POST"); view = "trace"; say("Đã dựng đồ thị truy vết."); }
    else if (act === "restore") { cache.restore = await api("/restore", "POST"); try { const e = await api("/evidence"); cache.restore = e.restore || cache.restore; } catch (_) { /* optional */ } view = "trace"; say("Đã chạy restore."); }
    else if (act === "reset") { await api("/reset", "POST"); cache = { cards: null, sync: null, gate: null, trace: null, restore: null, evidence: null }; view = "home"; say("Đã reset trạng thái trình chiếu (không xóa CVAT)."); }
  } catch (e) { say(e.message, true); }
  busy = false;
  document.querySelectorAll("button").forEach((b) => (b.disabled = false));
  await refresh();
}

function nav(d) {
  const i = SCREENS.indexOf(view); view = SCREENS[Math.max(0, Math.min(SCREENS.length - 1, i + d))];
  renderStageView(); say("Chỉ chuyển màn hình — backend không đổi.");
}

async function showNotes() {
  const box = $("notes"); box.hidden = !box.hidden;
  if (box.hidden) return;
  try { const n = await api("/notes/" + encodeURIComponent(view)); $("notes-text").textContent = n.note || n.text || JSON.stringify(n); }
  catch (e) { $("notes-text").textContent = e.message; }
}

document.querySelectorAll("#actions [data-act]").forEach((b) => b.addEventListener("click", () => run(b.dataset.act)));
document.querySelectorAll("#modes button").forEach((b) => b.addEventListener("click", () => {
  mode = b.dataset.mode; document.querySelectorAll("#modes button").forEach((x) => x.classList.toggle("on", x === b)); renderCam();
}));
$("reset").addEventListener("click", () => run("reset"));
$("next").addEventListener("click", () => nav(1));
$("back").addEventListener("click", () => nav(-1));
$("evidence").addEventListener("click", async () => {
  try { cache.evidence = await api("/evidence"); cache.gate = cache.gate || cache.evidence.gate; cache.restore = cache.restore || cache.evidence.restore; view = cache.evidence.gate && cache.evidence.gate.available ? "gate" : "trace"; renderStageView(); explain(); }
  catch (e) { say(e.message, true); }
});
document.addEventListener("keydown", (e) => { if (e.key === "n" || e.key === "N") showNotes(); else if (e.key === "ArrowRight") nav(1); else if (e.key === "ArrowLeft") nav(-1); });
refresh();
