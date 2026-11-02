"""LLM-judge the TextbookReasoning responses (free-text reference answers) with the NRP-hosted Qwen model.

The judge sees the question, the dataset reference_answer and the response's final message content (not its reasoning),
and returns JSON {"verdict": "correct"|"incorrect", "reason": ...}. Results go to judge/<uid>.json (resumable) and
judge_summary.json. Key: $NRP_API_KEY via a systemd EnvironmentFile; this script never reads key files.
Transient failures (429, 5xx, network, gateway cuts) retry with backoff and no attempt cap; 401/403 stop the run (exit 2).
"""
import hashlib, json, os, random, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

P = Path(__file__).parent
OUT = P / "judge"
OUT.mkdir(exist_ok=True)
URL = "https://ellm.nrp-nautilus.io/v1/chat/completions"
REQUEST = {"model": "qwen3", "temperature": 1.0, "top_p": 0.95, "top_k": 20, "max_tokens": 32768, "seed": 0}  # Qwen generation_config sampling, as in the NRP trial
WORKERS = int(os.environ.get("WORKERS", "8"))
JUDGE_TEMPLATE = """You are grading a student's answer to a textbook problem against the textbook's reference answer.

Problem:
{question}

Reference answer:
{reference}

Student's final response (only the final answer matters; ignore presentation):
{response}

Decide whether the student's final answer is equivalent to the reference answer. Accept algebraically or numerically equivalent forms, equivalent units, and reasonable rounding (about 1% relative difference). If the reference has several parts, every part must match. If the student gives no final answer, or a different one, it is incorrect. Judge only against the reference answer; do not re-solve the problem to overrule it.

Reply with only a JSON object: {{"verdict": "correct" or "incorrect", "reason": "<one sentence>"}}"""
RESPONSE_CHARS = 6000  # tail of the final message passed to the judge

prompts = {json.loads(l)["uid"]: json.loads(l) for l in open(P / "prompts.jsonl")}
gold = {json.loads(l)["uid"]: json.loads(l) for l in open(P / "data" / "gold.jsonl")}
uids = sorted(u for u, g in gold.items() if g["grader"] == "ungraded")
lock = threading.Lock()
stop = threading.Event()
stats = {"transient_errors": 0, "last_error": None, "blocker": None}


def log(msg):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
    with lock:
        with open(P / "judge.log", "a") as f:
            f.write(line + "\n")
    print(line, flush=True)


def question_of(uid):
    p = prompts[uid]["prompt"]
    return p.split("\n\n", 1)[1] if p.startswith("Solve the following problem.") else p


def build(uid):
    r = json.load(open(P / "responses" / f"{uid.replace('/', '__')}.json"))
    content = (r.get("content") or "").strip()
    return JUDGE_TEMPLATE.format(question=question_of(uid), reference=gold[uid]["gold"]["reference_answer"],
                                 response=content[-RESPONSE_CHARS:] if content else "(empty)")


def parse(text):
    for m in reversed(list(re.finditer(r"\{[^{}]*\"verdict\"[^{}]*\}", text or "", re.S))):
        try:
            v = json.loads(m.group(0))
            if v.get("verdict") in ("correct", "incorrect"):
                return v
        except json.JSONDecodeError:
            continue
    m = re.findall(r"\b(correct|incorrect)\b", (text or "").lower())
    return {"verdict": m[-1], "reason": "(parsed from text)"} if m else None


def work(uid):
    path = OUT / f"{uid}.json"
    if path.exists() and json.loads(path.read_text()).get("verdict"):
        return
    prompt = build(uid)
    attempt = 0
    while not stop.is_set():
        attempt += 1
        try:
            r = requests.post(URL, headers={"Authorization": f"Bearer {os.environ['NRP_API_KEY']}"},
                              json={**REQUEST, "messages": [{"role": "user", "content": prompt}]}, timeout=(30, 1300))
            if r.status_code in (401, 403):
                stats["blocker"] = f"HTTP {r.status_code}: {r.text[:300]}"
                log(f"BLOCKER {uid}: {stats['blocker']}")
                stop.set()
                return
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            body = r.json()
            msg = body["choices"][0]["message"]
            v = parse(msg.get("content"))
            if v is None:
                raise RuntimeError(f"unparseable verdict: {(msg.get('content') or '')[-200:]!r}")
            rec = {"uid": uid, "verdict": v["verdict"], "reason": v.get("reason"), "judge_content": msg.get("content"),
                   "judge_reasoning_chars": len(msg.get("reasoning_content") or msg.get("reasoning") or ""),
                   "finish_reason": body["choices"][0].get("finish_reason"), "usage": body.get("usage"),
                   "model": body.get("model"), "attempt": attempt, "at": time.time()}
            tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=1)); os.replace(tmp, path)
            log(f"ok {uid} verdict={v['verdict']} attempt={attempt}")
            return
        except Exception as e:
            with lock:
                stats["transient_errors"] += 1
                stats["last_error"] = f"{uid}: {type(e).__name__}: {str(e)[:200]}"
            delay = min(300, 5 * 2 ** min(attempt - 1, 6)) * (0.5 + random.random())
            log(f"retry {uid} attempt={attempt} in {delay:.0f}s: {type(e).__name__}: {str(e)[:200]}")
            stop.wait(delay)


if __name__ == "__main__":
    if not os.environ.get("NRP_API_KEY"):
        sys.exit("NRP_API_KEY unset: run through systemd with EnvironmentFile=/home/rebecca/.config/nrp-llm/nrp.env")
    manifest = {"version": 1, "purpose": "LLM judge for TextbookReasoning (free-text reference answers)",
                "judge": {"provider": "NRP managed LLM service", "endpoint": URL, "nrp_model": "qwen3",
                          "served_as": "Qwen/Qwen3.8-Flash-Next-FP8 per NRP catalog (nrp-llm-distill-20261022/models.json)",
                          "thinking": "server default (on, reasoning_effort xhigh); not sent"},
                "request": REQUEST, "template": JUDGE_TEMPLATE, "response_chars": RESPONSE_CHARS,
                "inputs": "question (OSR-2 prefix stripped), reference_answer, last 6000 chars of the response's final content",
                "n": len(uids), "judge_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "prompts_sha256": hashlib.sha256((P / "prompts.jsonl").read_bytes()).hexdigest()}
    (P / "judge_manifest.json").write_text(json.dumps(manifest, indent=1))
    msha = hashlib.sha256((P / "judge_manifest.json").read_bytes()).hexdigest()
    log(f"start: {len(uids)} items, workers={WORKERS}, judge_manifest={msha[:12]}")
    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(work, uids))
    recs = [json.loads((OUT / f"{u}.json").read_text()) for u in uids if (OUT / f"{u}.json").exists()]
    by_subject = {}
    for r in recs:
        s = prompts[r["uid"]]["meta"]["subject"]
        b = by_subject.setdefault(s, {"judged": 0, "correct": 0})
        b["judged"] += 1; b["correct"] += r["verdict"] == "correct"
    summary = {"judge_manifest_sha256": msha, "judged": len(recs), "of": len(uids),
               "correct": sum(r["verdict"] == "correct" for r in recs), "by_subject": by_subject,
               "transient_errors": stats["transient_errors"], "blocker": stats["blocker"]}
    (P / "judge_summary.json").write_text(json.dumps(summary, indent=1))
    log(f"end: {json.dumps(summary)}")
    sys.exit(2 if stats["blocker"] else (0 if len(recs) == len(uids) else 1))
