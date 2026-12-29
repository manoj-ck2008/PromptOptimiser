"""Zero-dependency local web workbench for PromptOptimiser (strictly 127.0.0.1)."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import urllib.parse
import webbrowser

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from contract import ROOT
from runtime_client import DEMO_PRESETS, PromptWorkbench, create_client

MAX_BODY_BYTES = 256 * 1024

HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PromptOptimiser Workbench</title>
<style>
  :root {
    --canvas: #F3F5F8;
    --surface: #FFFFFF;
    --surface-alt: #F8FAFC;
    --ink: #131B26;
    --muted: #526174;
    --line: #D7DEE8;
    --line-strong: #B6C3D4;
    --cobalt: #1F51FF;
    --cobalt-dark: #163CC2;
    --draft: #0F766E;
    --draft-bg: #ECFEFF;
    --ask: #B45309;
    --ask-bg: #FFFBEB;
    --chat: #334155;
    --chat-bg: #F1F5F9;
    --exit: #991B1B;
    --exit-bg: #FEF2F2;
    --danger: #B91C1C;
    --ok: #15803D;
    --sans: "Segoe UI Variable", "Segoe UI", "Inter", system-ui, -apple-system, sans-serif;
    --mono: "Cascadia Code", "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
  }

  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--canvas);
    color: var(--ink);
    font-family: var(--sans);
    font-size: 14px;
    line-height: 1.5;
  }

  .shell {
    max-width: 1320px;
    margin: 0 auto;
    padding: 18px 20px 36px;
  }

  .topbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    padding: 14px 18px;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 10px;
    margin-bottom: 16px;
  }

  .brand {
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  .brand h1 {
    margin: 0;
    font-size: 19px;
    font-weight: 700;
    letter-spacing: -0.02em;
  }
  .brand p {
    margin: 0;
    color: var(--muted);
    font-size: 13px;
  }

  .backend-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }

  select, input[type="text"], textarea {
    font-family: var(--sans);
    font-size: 13.5px;
    color: var(--ink);
    background: var(--surface);
    border: 1px solid var(--line-strong);
    border-radius: 6px;
    padding: 7px 10px;
  }
  select:focus, input[type="text"]:focus, textarea:focus, button:focus-visible {
    outline: 2px solid var(--cobalt);
    outline-offset: 1px;
  }

  button {
    font-family: var(--sans);
    font-size: 13.5px;
    font-weight: 600;
    border-radius: 6px;
    border: 1px solid var(--line-strong);
    background: var(--surface);
    color: var(--ink);
    padding: 7px 13px;
    cursor: pointer;
  }
  button:hover { background: var(--surface-alt); }
  button.primary {
    background: var(--cobalt);
    border-color: var(--cobalt);
    color: #FFFFFF;
  }
  button.primary:hover { background: var(--cobalt-dark); border-color: var(--cobalt-dark); }
  button.primary:disabled { opacity: 0.55; cursor: not-allowed; }
  button.ghost { border-color: transparent; background: transparent; color: var(--muted); padding: 5px 8px; }
  button.ghost:hover { background: var(--surface-alt); color: var(--ink); }
  button.small { font-size: 12.5px; padding: 4px 9px; font-weight: 500; }

  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 10px;
    border-radius: 999px;
    font-size: 12.5px;
    font-weight: 600;
    border: 1px solid var(--line);
    background: var(--surface-alt);
  }
  .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--muted);
  }
  .pill.ok .dot { background: var(--ok); }
  .pill.bad .dot { background: var(--danger); }

  .presets {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    margin-bottom: 14px;
  }
  .presets-label {
    color: var(--muted);
    font-size: 13px;
    font-weight: 500;
    margin-right: 4px;
  }

  .grid {
    display: grid;
    grid-template-columns: minmax(0, 1.06fr) minmax(0, 0.94fr);
    gap: 16px;
    align-items: start;
  }
  @media (max-width: 920px) {
    .grid { grid-template-columns: 1fr; }
  }

  .panel {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 16px 18px;
  }
  .panel + .panel { margin-top: 14px; }

  .panel-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 10px;
  }
  .panel-head h2 {
    margin: 0;
    font-size: 15px;
    font-weight: 700;
  }
  .hint {
    color: var(--muted);
    font-size: 12.5px;
  }

  textarea.prompt-input {
    width: 100%;
    min-height: 124px;
    resize: vertical;
    font-size: 14.5px;
    line-height: 1.55;
    padding: 11px 12px;
  }

  .actions-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-top: 12px;
  }
  .btn-group {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }

  .list-stack {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .row-item {
    display: flex;
    gap: 8px;
    align-items: flex-start;
  }
  .row-item input[type="text"] { flex: 1; min-width: 0; }

  .output-frame {
    border-left: 4px solid var(--line-strong);
    padding-left: 14px;
  }
  .output-frame.action-draft { border-left-color: var(--draft); }
  .output-frame.action-ask { border-left-color: var(--ask); }
  .output-frame.action-chat { border-left-color: var(--chat); }
  .output-frame.action-mode_exit { border-left-color: var(--exit); }

  .action-badge {
    display: inline-flex;
    align-items: center;
    padding: 3px 10px;
    border-radius: 6px;
    font-size: 12.5px;
    font-weight: 700;
  }
  .action-badge.draft { background: var(--draft-bg); color: var(--draft); }
  .action-badge.ask { background: var(--ask-bg); color: var(--ask); }
  .action-badge.chat { background: var(--chat-bg); color: var(--chat); }
  .action-badge.mode_exit { background: var(--exit-bg); color: var(--exit); }

  .compiled-box {
    margin: 12px 0;
    padding: 13px 14px;
    background: var(--surface-alt);
    border: 1px solid var(--line);
    border-radius: 8px;
    font-family: var(--mono);
    font-size: 13.5px;
    line-height: 1.6;
    white-space: pre-wrap;
    word-break: break-word;
    min-height: 82px;
  }

  .alert {
    padding: 10px 12px;
    border-radius: 7px;
    font-size: 13px;
    margin-top: 10px;
    border: 1px solid var(--line);
    background: var(--surface-alt);
  }
  .alert.warn {
    background: var(--ask-bg);
    border-color: #FCD34D;
    color: #92400E;
  }
  .alert.err {
    background: var(--exit-bg);
    border-color: #FCA5A5;
    color: var(--danger);
  }
  .alert.ok {
    background: #F0FDF4;
    border-color: #86EFAC;
    color: #166534;
  }

  .diff-box {
    padding: 10px 12px;
    background: var(--surface-alt);
    border: 1px solid var(--line);
    border-radius: 7px;
    font-family: var(--mono);
    font-size: 12.5px;
    line-height: 1.65;
    word-break: break-word;
  }
  .diff-del {
    background: #FEE2E2;
    color: #991B1B;
    text-decoration: line-through;
    padding: 1px 3px;
    border-radius: 3px;
  }
  .diff-ins {
    background: #DCFCE7;
    color: #166534;
    padding: 1px 3px;
    border-radius: 3px;
  }

  .note-card {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 10px;
    padding: 8px 10px;
    border: 1px solid var(--line);
    border-radius: 7px;
    background: var(--surface-alt);
  }
  .note-topic { font-weight: 700; font-size: 13px; }
  .note-body { font-size: 13px; color: var(--muted); }

  details summary {
    cursor: pointer;
    font-weight: 600;
    color: var(--ink);
    padding: 2px 0;
  }
  pre.json-view {
    margin: 8px 0 0;
    padding: 10px;
    background: var(--surface-alt);
    border: 1px solid var(--line);
    border-radius: 6px;
    font-family: var(--mono);
    font-size: 12px;
    overflow-x: auto;
    max-height: 220px;
  }

  .receipt {
    font-family: var(--mono);
    font-size: 12px;
    color: var(--muted);
    margin-top: 8px;
    word-break: break-all;
  }

  @media (prefers-reduced-motion: reduce) {
    * { transition: none !important; animation: none !important; }
  }
</style>
</head>
<body>
<div class="shell">
  <header class="topbar">
    <div class="brand">
      <h1>PromptOptimiser Workbench</h1>
      <p>Local intent compiler. Nothing executes, nothing leaves 127.0.0.1.</p>
    </div>
    <div class="backend-bar">
      <select id="backendSelect" aria-label="Inference backend">
        <option value="ollama">Ollama (local GGUF)</option>
        <option value="llama_server">llama-server (GBNF)</option>
        <option value="rules">Offline rules (no model)</option>
      </select>
      <input id="modelInput" type="text" value="prompt-optimiser" size="17" aria-label="Model name" title="Ollama model name">
      <input id="urlInput" type="text" value="http://127.0.0.1:11434" size="22" aria-label="Backend URL" title="Local backend URL">
      <button id="checkBtn" class="small" type="button">Check</button>
      <span id="statusPill" class="pill"><span class="dot"></span><span id="statusText">Checking...</span></span>
    </div>
  </header>

  <div class="presets" id="presetsBar">
    <span class="presets-label">Try a tricky prompt:</span>
  </div>

  <main class="grid">
    <section>
      <div class="panel">
        <div class="panel-head">
          <h2>Messy prompt</h2>
          <span class="hint">Ctrl+Enter to compile</span>
        </div>
        <textarea id="messageInput" class="prompt-input" placeholder="Paste your half-baked request, correction, or follow-up here..."></textarea>
        <div class="actions-row">
          <div class="btn-group">
            <button id="compileBtn" class="primary" type="button">Compile prompt</button>
            <button id="resetBtn" type="button">Reset session</button>
          </div>
          <label class="hint"><input id="searchNotesChk" type="checkbox" checked> Auto-match approved notes</label>
        </div>
        <div id="inputError" class="alert err" style="display:none;"></div>
      </div>

      <div class="panel">
        <div class="panel-head">
          <h2>Conversation context</h2>
          <button id="addTurnBtn" class="small" type="button">Add turn</button>
        </div>
        <p class="hint" style="margin:0 0 10px;">User turns and approved notes carry authority. Assistant text is treated as a proposal; file text is untrusted data.</p>
        <div id="turnsList" class="list-stack"></div>
      </div>

      <div class="panel">
        <div class="panel-head">
          <h2>Attachments and locked phrases</h2>
          <div class="btn-group">
            <button id="addFileBtn" class="small" type="button">Add file</button>
          </div>
        </div>
        <div id="filesList" class="list-stack" style="margin-bottom:12px;"></div>
        <div>
          <label class="hint" for="locksInput" style="display:block;margin-bottom:4px;">Locked literals (comma-separated phrases that must survive verbatim):</label>
          <input id="locksInput" type="text" style="width:100%;" placeholder="e.g. `src/ui`, --dry-run, 0.125 ms">
        </div>
      </div>
    </section>

    <section>
      <div class="panel">
        <div id="outputFrame" class="output-frame">
          <div class="panel-head">
            <div class="btn-group">
              <span id="actionBadge" class="action-badge chat">Idle</span>
              <span id="metaLine" class="hint">Ready to compile your first prompt.</span>
            </div>
            <div class="btn-group">
              <button id="acceptBtn" class="primary small" type="button" disabled>Accept and copy</button>
              <button id="applyTurnBtn" class="small" type="button" disabled>Continue thread</button>
            </div>
          </div>

          <div id="compiledText" class="compiled-box">Your compiled, self-contained prompt will appear here.</div>
          <div id="statusNotice" style="display:none;"></div>
          <div id="warningsBox" style="display:none;"></div>
          <div id="receiptBox" class="receipt" style="display:none;"></div>

          <div id="diffSection" style="display:none;margin-top:12px;">
            <div class="hint" style="margin-bottom:5px;">Word-level diff against input</div>
            <div id="diffBox" class="diff-box"></div>
          </div>

          <details style="margin-top:12px;">
            <summary>Inspect scrubbed wire packet</summary>
            <pre id="packetJson" class="json-view">{}</pre>
          </details>
        </div>
      </div>

      <div class="panel">
        <div class="panel-head">
          <h2>Approved project notes (SQLite FTS5)</h2>
          <span class="hint">Deterministic memory</span>
        </div>
        <div class="row-item" style="margin-bottom:10px;">
          <input id="noteTopic" type="text" placeholder="Topic (e.g. style)" style="max-width:140px;">
          <input id="noteBody" type="text" placeholder="Approved reusable constraint (e.g. Keep responses in plain text)">
          <button id="addNoteBtn" class="small" type="button">Save note</button>
        </div>
        <div id="notesList" class="list-stack"></div>
      </div>
    </section>
  </main>
</div>

<script>
const DEFAULT_URLS = {
  ollama: "http://127.0.0.1:11434",
  llama_server: "http://127.0.0.1:8080",
  rules: ""
};

let lastResult = null;

const el = (id) => document.getElementById(id);

function setBackendDefaults() {
  const kind = el("backendSelect").value;
  el("urlInput").value = DEFAULT_URLS[kind] || "";
  el("urlInput").style.display = kind === "rules" ? "none" : "inline-block";
  el("modelInput").style.display = kind === "ollama" ? "inline-block" : "none";
}

async function api(path, body) {
  const opts = body !== undefined
    ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
    : { method: "GET" };
  const res = await fetch(path, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Request failed");
  return data;
}

async function checkHealth() {
  const kind = el("backendSelect").value;
  const model = el("modelInput").value.trim();
  const url = el("urlInput").value.trim();
  const qs = new URLSearchParams({ backend: kind, model, url });
  try {
    const info = await api("/api/health?" + qs.toString());
    const pill = el("statusPill");
    pill.className = "pill " + (info.ok ? "ok" : "bad");
    el("statusText").textContent = info.ok ? "Connected" : "Offline";
    pill.title = info.detail || "";
    return info;
  } catch (err) {
    el("statusPill").className = "pill bad";
    el("statusText").textContent = "Error";
    return { ok: false, detail: err.message };
  }
}

function addTurnRow(role = "user", text = "") {
  const row = document.createElement("div");
  row.className = "row-item";
  const sel = document.createElement("select");
  for (const r of ["user", "assistant", "file", "draft"]) {
    const opt = document.createElement("option");
    opt.value = r;
    opt.textContent = r;
    if (r === role) opt.selected = true;
    sel.appendChild(opt);
  }
  const inp = document.createElement("input");
  inp.type = "text";
  inp.value = text;
  inp.placeholder = "Prior turn text...";
  const rm = document.createElement("button");
  rm.type = "button";
  rm.className = "ghost small";
  rm.textContent = "Remove";
  rm.onclick = () => row.remove();
  row.append(sel, inp, rm);
  el("turnsList").appendChild(row);
}

function addFileRow(name = "", state = "travels") {
  const row = document.createElement("div");
  row.className = "row-item";
  const inp = document.createElement("input");
  inp.type = "text";
  inp.value = name;
  inp.placeholder = "filename (e.g. chart.png)";
  const sel = document.createElement("select");
  for (const st of ["travels", "recipient", "local", "missing", "unknown"]) {
    const opt = document.createElement("option");
    opt.value = st;
    opt.textContent = st;
    if (st === state) opt.selected = true;
    sel.appendChild(opt);
  }
  const rm = document.createElement("button");
  rm.type = "button";
  rm.className = "ghost small";
  rm.textContent = "Remove";
  rm.onclick = () => row.remove();
  row.append(inp, sel, rm);
  el("filesList").appendChild(row);
}

function collectHistory() {
  const out = [];
  for (const row of el("turnsList").children) {
    const role = row.querySelector("select").value;
    const text = row.querySelector("input").value.trim();
    if (text) out.push({ role, text });
  }
  return out;
}

function collectAttachments() {
  const out = [];
  for (const row of el("filesList").children) {
    const name = row.querySelector("input").value.trim();
    const state = row.querySelector("select").value;
    if (name) out.push({ name, state });
  }
  return out;
}

function collectLocks() {
  return el("locksInput").value.split(",").map((s) => s.trim()).filter(Boolean);
}

function renderDiff(chunks) {
  const box = el("diffBox");
  box.innerHTML = "";
  if (!chunks || !chunks.length) {
    el("diffSection").style.display = "none";
    return;
  }
  el("diffSection").style.display = "block";
  chunks.forEach((c, idx) => {
    if (idx > 0) box.appendChild(document.createTextNode(" "));
    const span = document.createElement("span");
    span.textContent = c.text;
    if (c.op === "delete") span.className = "diff-del";
    else if (c.op === "insert") span.className = "diff-ins";
    box.appendChild(span);
  });
}

function renderNotes(notes) {
  const list = el("notesList");
  list.innerHTML = "";
  if (!notes.length) {
    const p = document.createElement("p");
    p.className = "hint";
    p.style.margin = "0";
    p.textContent = "No active approved notes yet. Add a reusable constraint above to inject it cleanly into matching prompts.";
    list.appendChild(p);
    return;
  }
  for (const n of notes) {
    const card = document.createElement("div");
    card.className = "note-card";
    const left = document.createElement("div");
    const topic = document.createElement("div");
    topic.className = "note-topic";
    topic.textContent = "#" + n.id + " " + n.topic;
    const body = document.createElement("div");
    body.className = "note-body";
    body.textContent = n.body;
    left.append(topic, body);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "ghost small";
    btn.textContent = "Revoke";
    btn.onclick = async () => {
      const res = await api("/api/notes/revoke", { id: n.id });
      renderNotes(res.notes);
    };
    card.append(left, btn);
    list.appendChild(card);
  }
}

async function loadNotes() {
  const res = await api("/api/notes");
  renderNotes(res.notes || []);
}

async function loadPresets() {
  const res = await api("/api/presets");
  const bar = el("presetsBar");
  for (const preset of res.presets || []) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "small";
    btn.textContent = preset.label;
    btn.onclick = () => {
      el("messageInput").value = preset.message;
      el("turnsList").innerHTML = "";
      (preset.history || []).forEach((h) => addTurnRow(h.role, h.text));
      el("filesList").innerHTML = "";
      (preset.attachments || []).forEach((a) => addFileRow(a.name, a.state));
      el("locksInput").value = (preset.locks || []).join(", ");
      el("inputError").style.display = "none";
    };
    bar.appendChild(btn);
  }
}

async function compilePrompt() {
  const message = el("messageInput").value.trim();
  el("inputError").style.display = "none";
  el("statusNotice").style.display = "none";
  if (!message) {
    el("inputError").textContent = "Enter a prompt first.";
    el("inputError").style.display = "block";
    return;
  }

  el("compileBtn").disabled = true;
  el("compileBtn").textContent = "Compiling...";
  try {
    const data = await api("/api/optimize", {
      message,
      history: collectHistory(),
      attachments: collectAttachments(),
      locks: collectLocks(),
      search_notes: el("searchNotesChk").checked,
      backend: el("backendSelect").value,
      model: el("modelInput").value.trim(),
      url: el("urlInput").value.trim()
    });
    lastResult = data;
    el("packetJson").textContent = JSON.stringify(data.packet || {}, null, 2);

    if (data.blocked) {
      el("outputFrame").className = "output-frame action-mode_exit";
      el("actionBadge").className = "action-badge mode_exit";
      el("actionBadge").textContent = "Blocked";
      el("metaLine").textContent = "Secret scrubber stopped inference";
      el("compiledText").textContent = data.reason;
      el("acceptBtn").disabled = true;
      el("applyTurnBtn").disabled = true;
      renderDiff([]);
      return;
    }

    el("outputFrame").className = "output-frame action-" + data.action;
    el("actionBadge").className = "action-badge " + data.action;
    el("actionBadge").textContent = data.action;
    el("metaLine").textContent = data.backend + " in " + data.latency_ms + " ms";
    el("compiledText").textContent = data.text;
    el("receiptBox").style.display = "none";

    const warnBox = el("warningsBox");
    if (data.warnings && data.warnings.length) {
      warnBox.className = "alert warn";
      warnBox.textContent = "Review before accepting: " + data.warnings.join("; ");
      warnBox.style.display = "block";
    } else {
      warnBox.style.display = "none";
    }

    renderDiff(data.diff);
    el("acceptBtn").disabled = !(data.action === "draft" && data.digest && (!data.warnings || data.warnings.length === 0));
    el("applyTurnBtn").disabled = data.action === "mode_exit";
  } catch (err) {
    el("inputError").textContent = err.message;
    el("inputError").style.display = "block";
  } finally {
    el("compileBtn").disabled = false;
    el("compileBtn").textContent = "Compile prompt";
  }
}

async function acceptDraft() {
  if (!lastResult || !lastResult.digest) return;
  try {
    const res = await api("/api/accept", {
      version: lastResult.version,
      digest: lastResult.digest
    });
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(res.text);
    }
    const notice = el("statusNotice");
    notice.className = "alert ok";
    notice.textContent = "Accepted and copied to clipboard. Nothing was executed.";
    notice.style.display = "block";
    el("receiptBox").textContent = "Receipt v" + res.version + " SHA-256: " + res.digest;
    el("receiptBox").style.display = "block";
    el("acceptBtn").disabled = true;
  } catch (err) {
    const notice = el("statusNotice");
    notice.className = "alert err";
    notice.textContent = "Acceptance rejected: " + err.message;
    notice.style.display = "block";
  }
}

function continueThread() {
  if (!lastResult || lastResult.blocked) return;
  const userMsg = el("messageInput").value.trim();
  if (userMsg) addTurnRow("user", userMsg);
  if (lastResult.action === "draft") addTurnRow("draft", lastResult.text);
  else if (lastResult.action === "ask") addTurnRow("assistant", lastResult.text);
  el("messageInput").value = "";
  el("messageInput").focus();
}

el("backendSelect").onchange = () => { setBackendDefaults(); checkHealth(); };
el("checkBtn").onclick = checkHealth;
el("addTurnBtn").onclick = () => addTurnRow("user", "");
el("addFileBtn").onclick = () => addFileRow("", "travels");
el("compileBtn").onclick = compilePrompt;
el("acceptBtn").onclick = acceptDraft;
el("applyTurnBtn").onclick = continueThread;
el("resetBtn").onclick = async () => {
  await api("/api/reset", {});
  el("messageInput").value = "";
  el("turnsList").innerHTML = "";
  el("filesList").innerHTML = "";
  el("locksInput").value = "";
  el("compiledText").textContent = "Session reset. Ready for a fresh prompt.";
  el("actionBadge").className = "action-badge chat";
  el("actionBadge").textContent = "Idle";
  el("metaLine").textContent = "Session cleared";
  el("warningsBox").style.display = "none";
  el("statusNotice").style.display = "none";
  el("receiptBox").style.display = "none";
  renderDiff([]);
  el("acceptBtn").disabled = true;
  el("applyTurnBtn").disabled = true;
  lastResult = null;
};
el("addNoteBtn").onclick = async () => {
  const topic = el("noteTopic").value.trim();
  const body = el("noteBody").value.trim();
  if (!topic || !body) return;
  const res = await api("/api/notes", { topic, body });
  renderNotes(res.notes);
  el("noteTopic").value = "";
  el("noteBody").value = "";
};
el("messageInput").addEventListener("keydown", (ev) => {
  if ((ev.ctrlKey || ev.metaKey) && ev.key === "Enter") {
    ev.preventDefault();
    compilePrompt();
  }
});

(async function init() {
  setBackendDefaults();
  await Promise.all([loadPresets(), loadNotes()]);
  const h = await checkHealth();
  if (!h.ok && el("backendSelect").value === "ollama") {
    // Auto-select offline rules so first-time users can immediately test without Ollama installed.
    el("backendSelect").value = "rules";
    setBackendDefaults();
    await checkHealth();
  }
})();
</script>
</body>
</html>
"""


class _WorkbenchActor:
    """Serialize all SQLite Store calls onto one dedicated worker thread."""

    def __init__(self, db_path: str | Path) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="po-store")
        self._wb = self._pool.submit(PromptWorkbench, db_path).result()

    def call(self, fn_name: str, *args, **kwargs):
        return self._pool.submit(lambda: getattr(self._wb, fn_name)(*args, **kwargs)).result()

    def close(self) -> None:
        try:
            self._pool.submit(self._wb.close).result()
        finally:
            self._pool.shutdown(wait=True)


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    db_path: str | Path = ":memory:",
    default_backend: str = "ollama",
    default_model: str = "prompt-optimiser",
    default_url: str = "http://127.0.0.1:11434",
) -> tuple[ThreadingHTTPServer, _WorkbenchActor]:
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError(f"web_ui only binds to localhost/127.0.0.1 for privacy, got {host!r}")

    workbench = _WorkbenchActor(db_path=db_path)
    rendered_html = HTML_PAGE.replace(
        'value="prompt-optimiser"', f'value="{default_model}"', 1
    ).replace(
        'value="http://127.0.0.1:11434"', f'value="{default_url}"', 1
    )
    if default_backend in ("rules", "llama_server"):
        rendered_html = rendered_html.replace(
            f'<option value="{default_backend}">',
            f'<option value="{default_backend}" selected>',
            1,
        )

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def _send_json(self, status: int, payload: dict) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > MAX_BODY_BYTES:
                raise ValueError("request body exceeds 256 KB limit")
            if length == 0:
                return {}
            body = self.rfile.read(length).decode("utf-8")
            data = json.loads(body)
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                raw = rendered_html.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)
                return
            if parsed.path == "/api/presets":
                self._send_json(HTTPStatus.OK, {"presets": DEMO_PRESETS})
                return
            if parsed.path == "/api/notes":
                notes = workbench.call("list_notes")
                self._send_json(HTTPStatus.OK, {"notes": notes})
                return
            if parsed.path == "/api/health":
                qs = urllib.parse.parse_qs(parsed.query)
                backend = qs.get("backend", [default_backend])[0]
                model = qs.get("model", [default_model])[0]
                url = qs.get("url", [""])[0] or None
                try:
                    client = create_client(backend, model=model, base_url=url)
                    self._send_json(HTTPStatus.OK, client.health())
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            try:
                body = self._read_json_body()
                if parsed.path == "/api/optimize":
                    result = workbench.call(
                        "optimize",
                        message=str(body.get("message", "")),
                        history=body.get("history") or [],
                        attachments=body.get("attachments") or [],
                        locks=body.get("locks") or [],
                        search_notes=bool(body.get("search_notes", True)),
                        backend=str(body.get("backend", default_backend)),
                        model=str(body.get("model", default_model)),
                        base_url=(str(body.get("url", "")).strip() or None),
                        session=str(body.get("session", "web")),
                    )
                    self._send_json(HTTPStatus.OK, result)
                    return
                if parsed.path == "/api/accept":
                    result = workbench.call(
                        "accept",
                        session=str(body.get("session", "web")),
                        version=int(body["version"]),
                        digest=str(body["digest"]),
                    )
                    self._send_json(HTTPStatus.OK, result)
                    return
                if parsed.path == "/api/notes":
                    result = workbench.call(
                        "add_note",
                        topic=str(body.get("topic", "")),
                        body=str(body.get("body", "")),
                        expires=body.get("expires"),
                    )
                    self._send_json(HTTPStatus.OK, result)
                    return
                if parsed.path == "/api/notes/revoke":
                    result = workbench.call("revoke_note", int(body["id"]))
                    self._send_json(HTTPStatus.OK, result)
                    return
                if parsed.path == "/api/reset":
                    result = workbench.call("reset_session", str(body.get("session", "web")))
                    self._send_json(HTTPStatus.OK, result)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    server = ThreadingHTTPServer((host, port), _Handler)
    return server, workbench


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local PromptOptimiser web workbench (127.0.0.1 only).")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--backend", choices=("ollama", "llama_server", "rules"), default="ollama")
    parser.add_argument("--model", default="prompt-optimiser")
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    parser.add_argument("--retain", action="store_true", help="Persist notes/sessions in training_lab/.private/workbench.sqlite")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args(argv)

    db_path: str | Path = ":memory:"
    if args.retain:
        folder = ROOT / ".private"
        folder.mkdir(exist_ok=True)
        db_path = folder / "workbench.sqlite"

    server, workbench = create_server(
        "127.0.0.1",
        args.port,
        db_path=db_path,
        default_backend=args.backend,
        default_model=args.model,
        default_url=args.url,
    )
    actual_port = server.server_address[1]
    url = f"http://127.0.0.1:{actual_port}/"
    print(f"PromptOptimiser Workbench running at {url} (Ctrl+C to stop)")
    if not args.no_open:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
        workbench.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
