#!/usr/bin/env python3
"""Serve a local UI for comparing pass@64 responses across models.

The server reads per_doc_outcomes.csv to find the sample JSONL row for each
task/model/doc_id. It loads sample rows lazily, including gs:// paths through
`gcloud storage cat`, and serves a small vanilla-JS interface.
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image


DEFAULT_ANALYSIS_DIR = Path("/home/rebecca/lmms_eval/pass64_failure_intersections")
MODEL_ORDER = ["Qwen3-VL 8B Instruct", "Qwen3-VL 8B Thinking", "Vero 8I", "Vero 8T"]
TASK_LABELS = {
    "cv_bench": "CV-Bench",
    "chartqa": "ChartQA",
    "mmmu_pro_vision": "MMMU Pro Vision",
    "realworldqa": "RealWorldQA",
    "vstar_bench": "V* Bench",
}
TASK_DATASETS = {
    "chartqa": {"path": "lmms-lab/ChartQA", "name": None, "split": "test", "fields": ["image"]},
    "cv_bench": {"path": "nyu-visionx/CV-Bench", "name": "default", "split": "test", "fields": ["image"]},
    "mmmu_pro_vision": {"path": "MMMU/MMMU_Pro", "name": "vision", "split": "test", "fields": ["image"]},
    "realworldqa": {"path": "lmms-lab/RealWorldQA", "name": None, "split": "test", "fields": ["image"]},
    "vstar_bench": {"path": "lmms-lab/vstar-bench", "name": None, "split": "test", "fields": ["image"]},
}


def load_outcomes(path: Path) -> dict:
    by_task_doc: dict[str, dict[str, dict]] = defaultdict(lambda: defaultdict(dict))
    models_by_task: dict[str, set[str]] = defaultdict(set)
    docs_by_task: dict[str, set[str]] = defaultdict(set)
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            task = row["task"]
            model = row["model"]
            doc_id = str(row["doc_id"])
            models_by_task[task].add(model)
            docs_by_task[task].add(doc_id)
            by_task_doc[task][doc_id][model] = {
                "task": task,
                "model": model,
                "doc_id": doc_id,
                "target": row.get("target", ""),
                "correct_count": int(row["correct_count"]),
                "n_completions": int(row["n_completions"]),
                "source_run": row.get("source_run", ""),
                "source_sample": row.get("source_sample", ""),
            }
    return {
        "by_task_doc": by_task_doc,
        "models_by_task": {task: sorted(models, key=model_sort_key) for task, models in models_by_task.items()},
        "docs_by_task": {task: sorted(docs, key=doc_sort_key) for task, docs in docs_by_task.items()},
    }


def model_sort_key(model: str) -> tuple[int, str]:
    return (MODEL_ORDER.index(model) if model in MODEL_ORDER else 99, model)


def doc_sort_key(doc_id: str) -> tuple[int, str]:
    return (int(doc_id), doc_id) if doc_id.isdigit() else (10**12, doc_id)


def read_source_lines(source: str) -> list[str]:
    if source.startswith("gs://"):
        result = subprocess.run(
            ["gcloud", "storage", "cat", source],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return result.stdout.splitlines()
    return Path(source).read_text().splitlines()


@lru_cache(maxsize=128)
def read_doc_row(source: str, doc_id: str) -> dict:
    for line in read_source_lines(source):
        if not line.strip():
            continue
        row = json.loads(line)
        if str(row.get("doc_id")) == str(doc_id):
            return row
    raise KeyError(f"doc_id={doc_id} not found in {source}")


def flatten_responses(row: dict) -> list[str]:
    responses = row.get("filtered_resps")
    if responses is None:
        responses = row.get("resps")
    if not isinstance(responses, list):
        return []
    if len(responses) == 1 and isinstance(responses[0], list):
        responses = responses[0]
    flat = []
    for item in responses:
        if isinstance(item, list):
            flat.extend(str(x) for x in item)
        else:
            flat.append(str(item))
    return flat


ANSWER_PATTERNS = [
    re.compile(r"(?:final\s+answer|answer)\s*(?:is|:)?\s*\\?boxed\{?\(?([A-H])\)?\}?", re.I),
    re.compile(r"\\boxed\{?\(?([A-H])\)?\}?", re.I),
    re.compile(r"(?:final\s+answer|answer)\s*(?:is|:)?\s*\(?([A-H])\)?", re.I),
    re.compile(r"\(([A-H])\)"),
]


def heuristic_answer(text: str) -> str:
    tail = text[-1000:]
    for pattern in ANSWER_PATTERNS:
        matches = list(pattern.finditer(tail))
        if matches:
            return matches[-1].group(1).upper()
    compact = tail.strip()
    if compact:
        match = re.search(r"\b([A-H])\b", compact[-80:])
        if match:
            return match.group(1).upper()
    return "?"


def response_payload(outcome: dict) -> dict:
    sample_row = read_doc_row(outcome["source_sample"], outcome["doc_id"])
    responses = flatten_responses(sample_row)
    answers = [heuristic_answer(resp) for resp in responses]
    answer_counts = Counter(answers)
    prompt = sample_row.get("input") or sample_row.get("prompt") or ""
    target = sample_row.get("target", outcome["target"])
    return {
        **outcome,
        "target": target,
        "input": prompt,
        "sample_metrics": {
            key: sample_row.get(key)
            for key in ["pass@1", "pass@3", "pass@5", "pass@10", "pass@16", "pass@32", "pass@64"]
            if key in sample_row
        },
        "heuristic_answer_counts": dict(sorted(answer_counts.items())),
        "responses": responses,
    }


def load_datasets_module():
    try:
        import datasets  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "The `datasets` package is required for image display. "
            "Start this server with /home/rebecca/.venvs/qwen3vl-grpo-vllm/bin/python."
        ) from exc
    return datasets


@lru_cache(maxsize=8)
def load_task_dataset(task: str):
    if task not in TASK_DATASETS:
        raise KeyError(f"No dataset mapping configured for task {task}")
    datasets = load_datasets_module()
    cfg = TASK_DATASETS[task]
    kwargs = {"split": cfg["split"]}
    if cfg["name"]:
        return datasets.load_dataset(cfg["path"], cfg["name"], **kwargs)
    return datasets.load_dataset(cfg["path"], **kwargs)


def image_fields_for_doc(task: str, doc: dict) -> list[str]:
    if task == "mmmu_pro_vision":
        fields = []
        for key in sorted(doc):
            if key.startswith("image_") and doc.get(key) is not None:
                fields.append(key)
        if fields:
            return fields
    return [field for field in TASK_DATASETS.get(task, {}).get("fields", []) if field in doc and doc.get(field) is not None]


@lru_cache(maxsize=512)
def image_count(task: str, doc_id: str) -> int:
    try:
        dataset = load_task_dataset(task)
        doc = dataset[int(doc_id)]
        return len(image_fields_for_doc(task, doc))
    except Exception:
        return 0


def coerce_image_to_jpeg_bytes(value) -> bytes:
    if isinstance(value, Image.Image):
        image = value
    elif isinstance(value, bytes):
        image = Image.open(io.BytesIO(value))
    elif isinstance(value, str):
        if Path(value).exists():
            image = Image.open(value)
        else:
            payload = value.strip()
            if payload.startswith("data:"):
                _, _, payload = payload.partition(",")
            payload = "".join(payload.split())
            payload += "=" * (-len(payload) % 4)
            image = Image.open(io.BytesIO(base64.b64decode(payload, validate=False)))
    else:
        raise TypeError(f"Unsupported image value type: {type(value).__name__}")
    out = io.BytesIO()
    image.convert("RGB").save(out, format="JPEG", quality=88, optimize=True)
    return out.getvalue()


def load_image_bytes(task: str, doc_id: str, index: int) -> bytes:
    dataset = load_task_dataset(task)
    doc = dataset[int(doc_id)]
    fields = image_fields_for_doc(task, doc)
    if index < 0 or index >= len(fields):
        raise IndexError(f"Image index {index} outside 0..{len(fields) - 1}")
    return coerce_image_to_jpeg_bytes(doc[fields[index]])


HTML_PAGE = r"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Pass@64 Response Browser</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f7f7f4;
      --panel: #ffffff;
      --text: #1e2329;
      --muted: #68717d;
      --line: #d8d8d2;
      --qwen: #1b76d2;
      --think: #dc8969;
      --vero-i: #483e8c;
      --vero-t: #008a7a;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    header {
      padding: 14px 18px;
      border-bottom: 1px solid var(--line);
      background: #fff;
      position: sticky;
      top: 0;
      z-index: 5;
    }
    header h1 { margin: 0 0 10px; font-size: 18px; }
    .controls {
      display: grid;
      grid-template-columns: 160px minmax(180px, 1fr) 180px minmax(260px, 1.2fr) 120px;
      gap: 10px;
      align-items: end;
    }
    label { display: grid; gap: 4px; font-size: 12px; color: var(--muted); }
    select, input, button {
      font: inherit;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #fff;
      color: var(--text);
      min-height: 34px;
      padding: 6px 8px;
    }
    button {
      background: #1e2329;
      color: #fff;
      cursor: pointer;
      border-color: #1e2329;
    }
    main { padding: 16px 18px 28px; }
    .docbar {
      display: grid;
      grid-template-columns: 320px 1fr;
      gap: 14px;
      margin-bottom: 14px;
    }
    .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px;
      min-width: 0;
    }
    .doclist {
      height: calc(100vh - 190px);
      overflow: auto;
      padding: 0;
    }
    .docitem {
      width: 100%;
      display: grid;
      grid-template-columns: 64px 1fr;
      gap: 8px;
      padding: 8px 10px;
      border: 0;
      border-bottom: 1px solid #ecece7;
      background: #fff;
      color: var(--text);
      text-align: left;
      border-radius: 0;
      cursor: pointer;
    }
    .docitem.active { background: #eef4fb; }
    .docid { font-variant-numeric: tabular-nums; color: var(--muted); }
    .target { font-weight: 600; }
    .cards {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 12px;
      align-items: start;
    }
    .model-card {
      background: #fff;
      border: 1px solid var(--line);
      border-radius: 8px;
      overflow: hidden;
    }
    .model-head {
      padding: 10px 12px;
      border-bottom: 1px solid var(--line);
      display: flex;
      justify-content: space-between;
      gap: 8px;
      align-items: center;
    }
    .model-name { font-weight: 700; }
    .pill {
      display: inline-flex;
      align-items: center;
      min-height: 22px;
      padding: 2px 7px;
      border-radius: 999px;
      background: #f1f1ed;
      color: var(--muted);
      font-size: 12px;
      white-space: nowrap;
    }
    .card-body { padding: 10px 12px; }
    pre {
      margin: 0;
      white-space: pre-wrap;
      word-break: break-word;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12px;
      line-height: 1.42;
    }
    .prompt pre { max-height: 190px; overflow: auto; }
    .image-strip {
      display: flex;
      gap: 10px;
      overflow-x: auto;
      margin-bottom: 10px;
      padding-bottom: 4px;
    }
    .image-strip img {
      max-height: 360px;
      max-width: min(100%, 520px);
      object-fit: contain;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #fafafa;
    }
    .resp {
      border-top: 1px solid #ecece7;
      padding: 10px 12px;
    }
    .resp summary {
      cursor: pointer;
      color: var(--muted);
      font-size: 13px;
    }
    .meta-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 8px;
      margin: 10px 0;
    }
    .metric {
      border: 1px solid #ecece7;
      border-radius: 6px;
      padding: 7px;
      background: #fbfbf8;
    }
    .metric span { display: block; color: var(--muted); font-size: 11px; }
    .metric strong { font-size: 15px; }
    .error { color: #a32020; }
    @media (max-width: 900px) {
      .controls, .docbar { grid-template-columns: 1fr; }
      .doclist { height: 240px; }
    }
  </style>
</head>
<body>
  <header>
    <h1>Pass@64 Response Browser</h1>
    <div class="controls">
      <label>Task<select id="task"></select></label>
      <label>Doc search<input id="query" placeholder="doc id, target, or model outcome"></label>
      <label>Outcome<select id="outcome">
        <option value="">All docs</option>
        <option value="any_zero">Any model c=0</option>
        <option value="disagree">Models differ</option>
        <option value="qwen_rescue">Qwen Instruct rescue vs Vero</option>
        <option value="vero_rescue">Vero rescue vs Qwen Instruct</option>
      </select></label>
      <label>Models<select id="models" multiple size="4"></select></label>
      <button id="load">Load</button>
    </div>
  </header>
  <main>
    <div class="docbar">
      <section class="panel doclist" id="doclist"></section>
      <section class="panel">
        <div class="image-strip" id="images"></div>
        <div class="prompt"><pre id="prompt">Select a document to compare responses.</pre></div>
      </section>
    </div>
    <section class="cards" id="cards"></section>
  </main>
<script>
const taskEl = document.querySelector("#task");
const modelEl = document.querySelector("#models");
const queryEl = document.querySelector("#query");
const outcomeEl = document.querySelector("#outcome");
const docListEl = document.querySelector("#doclist");
const promptEl = document.querySelector("#prompt");
const imagesEl = document.querySelector("#images");
const cardsEl = document.querySelector("#cards");
let meta = null;
let currentDocs = [];
let currentDoc = null;

async function api(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(await res.text());
  return await res.json();
}

function modelColor(model) {
  if (model.includes("Thinking") && model.includes("Qwen")) return "var(--think)";
  if (model.includes("Instruct")) return "var(--qwen)";
  if (model.includes("8I")) return "var(--vero-i)";
  if (model.includes("8T")) return "var(--vero-t)";
  return "#333";
}

function selectedModels() {
  return Array.from(modelEl.selectedOptions).map(o => o.value);
}

function fillModels(task) {
  modelEl.innerHTML = "";
  for (const model of meta.models_by_task[task] || []) {
    const opt = document.createElement("option");
    opt.value = model;
    opt.textContent = model;
    opt.selected = true;
    modelEl.appendChild(opt);
  }
}

async function loadDocs() {
  const params = new URLSearchParams({task: taskEl.value, q: queryEl.value, outcome: outcomeEl.value});
  currentDocs = await api(`/api/docs?${params}`);
  renderDocs();
}

function renderDocs() {
  docListEl.innerHTML = "";
  for (const doc of currentDocs.slice(0, 1000)) {
    const button = document.createElement("button");
    button.className = "docitem" + (currentDoc === doc.doc_id ? " active" : "");
    button.onclick = () => loadCompare(doc.doc_id);
    const counts = Object.entries(doc.correct_counts).map(([m,c]) => `${m.replace("Qwen3-VL 8B ","Q ").replace("Vero ","V")}:${c}`).join(" ");
    button.innerHTML = `<span class="docid">#${doc.doc_id}</span><span><span class="target">${escapeHtml(doc.target || "")}</span><br><small>${escapeHtml(counts)}</small></span>`;
    docListEl.appendChild(button);
  }
}

async function loadCompare(docId) {
  currentDoc = String(docId);
  renderDocs();
  cardsEl.innerHTML = `<div class="panel">Loading sample rows...</div>`;
  promptEl.textContent = "Loading...";
  imagesEl.innerHTML = "";
  const params = new URLSearchParams({task: taskEl.value, doc_id: currentDoc, models: selectedModels().join("|")});
  try {
    const payload = await api(`/api/compare?${params}`);
    renderCompare(payload);
  } catch (err) {
    cardsEl.innerHTML = `<div class="panel error">${escapeHtml(String(err))}</div>`;
  }
}

function renderCompare(payload) {
  promptEl.textContent = payload.input || "(no prompt found)";
  imagesEl.innerHTML = "";
  for (const url of payload.image_urls || []) {
    const img = document.createElement("img");
    img.src = url;
    img.loading = "lazy";
    img.alt = `input image for ${payload.task} doc ${payload.doc_id}`;
    imagesEl.appendChild(img);
  }
  cardsEl.innerHTML = "";
  for (const model of payload.models) {
    const card = document.createElement("article");
    card.className = "model-card";
    card.style.borderTop = `4px solid ${modelColor(model.model)}`;
    const pass = model.sample_metrics || {};
    const counts = Object.entries(model.heuristic_answer_counts || {}).map(([k,v]) => `${k}:${v}`).join(" ");
    const responses = model.responses || [];
    card.innerHTML = `
      <div class="model-head">
        <div class="model-name">${escapeHtml(model.model)}</div>
        <span class="pill">c=${model.correct_count}/${model.n_completions}</span>
      </div>
      <div class="card-body">
        <div class="meta-grid">
          <div class="metric"><span>target</span><strong>${escapeHtml(String(model.target || ""))}</strong></div>
          <div class="metric"><span>pass@1</span><strong>${fmt(pass["pass@1"])}</strong></div>
          <div class="metric"><span>pass@64</span><strong>${fmt(pass["pass@64"])}</strong></div>
        </div>
        <div class="metric"><span>heuristic answer counts</span><strong>${escapeHtml(counts || "n/a")}</strong></div>
      </div>
      ${responses.map((resp, i) => `
        <details class="resp" ${i === 0 ? "open" : ""}>
          <summary>completion ${i + 1}</summary>
          <pre>${escapeHtml(resp)}</pre>
        </details>`).join("")}
    `;
    cardsEl.appendChild(card);
  }
}

function fmt(value) {
  if (value === undefined || value === null || value === "") return "n/a";
  return (Number(value) * 100).toFixed(2) + "%";
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
}

async function init() {
  meta = await api("/api/meta");
  for (const task of meta.tasks) {
    const opt = document.createElement("option");
    opt.value = task;
    opt.textContent = meta.task_labels[task] || task;
    taskEl.appendChild(opt);
  }
  fillModels(taskEl.value);
  await loadDocs();
  if (currentDocs.length) await loadCompare(currentDocs[0].doc_id);
}

taskEl.onchange = async () => { fillModels(taskEl.value); await loadDocs(); if (currentDocs.length) await loadCompare(currentDocs[0].doc_id); };
queryEl.oninput = () => loadDocs();
outcomeEl.onchange = () => loadDocs();
document.querySelector("#load").onclick = () => currentDoc ? loadCompare(currentDoc) : null;
init().catch(err => { document.body.innerHTML = `<pre>${escapeHtml(String(err))}</pre>`; });
</script>
</body>
</html>
"""


class ResponseBrowserHandler(BaseHTTPRequestHandler):
    server_version = "Pass64ResponseBrowser/0.1"

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/":
                self.send_html(HTML_PAGE)
            elif parsed.path == "/api/meta":
                self.send_json(self.meta_payload())
            elif parsed.path == "/api/docs":
                self.send_json(self.docs_payload(parse_qs(parsed.query)))
            elif parsed.path == "/api/compare":
                self.send_json(self.compare_payload(parse_qs(parsed.query)))
            elif parsed.path == "/api/image":
                self.send_image(parse_qs(parsed.query))
            else:
                self.send_error(404, "not found")
        except Exception as exc:
            print(f"[server] error: {exc}", file=sys.stderr)
            self.send_error(500, html.escape(str(exc)))

    @property
    def data(self) -> dict:
        return self.server.data  # type: ignore[attr-defined]

    def meta_payload(self) -> dict:
        tasks = sorted(self.data["docs_by_task"], key=lambda task: list(TASK_LABELS).index(task) if task in TASK_LABELS else 99)
        return {
            "tasks": tasks,
            "task_labels": TASK_LABELS,
            "models_by_task": self.data["models_by_task"],
        }

    def docs_payload(self, query: dict[str, list[str]]) -> list[dict]:
        task = query.get("task", [""])[0]
        text = query.get("q", [""])[0].strip().lower()
        outcome = query.get("outcome", [""])[0]
        docs = []
        for doc_id in self.data["docs_by_task"].get(task, []):
            models = self.data["by_task_doc"][task][doc_id]
            correct_counts = {model: row["correct_count"] for model, row in models.items()}
            target = next(iter(models.values())).get("target", "")
            if text and text not in doc_id.lower() and text not in str(target).lower():
                continue
            if outcome and not matches_outcome(outcome, correct_counts):
                continue
            docs.append({"doc_id": doc_id, "target": target, "correct_counts": correct_counts})
        return docs

    def compare_payload(self, query: dict[str, list[str]]) -> dict:
        task = query.get("task", [""])[0]
        doc_id = query.get("doc_id", [""])[0]
        requested = query.get("models", [""])[0].split("|") if query.get("models") else []
        available = self.data["by_task_doc"].get(task, {}).get(doc_id, {})
        models = [model for model in requested if model in available] or sorted(available, key=model_sort_key)
        payloads = [response_payload(available[model]) for model in models]
        prompt = next((payload.get("input", "") for payload in payloads if payload.get("input")), "")
        urls = [
            f"/api/image?task={task}&doc_id={doc_id}&index={index}"
            for index in range(image_count(task, doc_id))
        ]
        return {"task": task, "doc_id": doc_id, "input": prompt, "image_urls": urls, "models": payloads}

    def send_json(self, value) -> None:
        body = json.dumps(value).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_html(self, value: str) -> None:
        body = value.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_image(self, query: dict[str, list[str]]) -> None:
        task = query.get("task", [""])[0]
        doc_id = query.get("doc_id", [""])[0]
        index = int(query.get("index", ["0"])[0])
        body = load_image_bytes(task, doc_id, index)
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Cache-Control", "max-age=86400")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args) -> None:
        print(f"[server] {self.address_string()} - {fmt % args}", file=sys.stderr)


def matches_outcome(outcome: str, counts: dict[str, int]) -> bool:
    values = list(counts.values())
    if outcome == "any_zero":
        return any(value == 0 for value in values)
    if outcome == "disagree":
        return len(set(value > 0 for value in values)) > 1 or len(set(values)) > 1
    qwen = counts.get("Qwen3-VL 8B Instruct")
    veros = [counts.get("Vero 8I"), counts.get("Vero 8T")]
    veros = [value for value in veros if value is not None]
    if outcome == "qwen_rescue":
        return qwen is not None and qwen > 0 and any(value == 0 for value in veros)
    if outcome == "vero_rescue":
        return qwen == 0 and any(value > 0 for value in veros)
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", type=Path, default=DEFAULT_ANALYSIS_DIR)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("HF_HOME", "/home/rebecca/bucket/hf_cache")
    os.environ.setdefault("HF_HUB_CACHE", "/home/rebecca/bucket/hf_cache/hub")
    os.environ.setdefault("HF_DATASETS_CACHE", "/home/rebecca/bucket/eval_datasets_cache")
    data = load_outcomes(args.analysis_dir / "per_doc_outcomes.csv")
    server = ThreadingHTTPServer((args.host, args.port), ResponseBrowserHandler)
    server.data = data  # type: ignore[attr-defined]
    print(f"Serving response browser at http://{args.host}:{args.port}")
    print("Press Ctrl-C to stop.")
    server.serve_forever()


if __name__ == "__main__":
    main()
