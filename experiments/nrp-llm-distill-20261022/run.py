"""Run prompts once against an NRP model with the request settings in <model_dir>/manifest.json.

  python3 run.py models/<model> [--uids-file smoke_uids.txt] [uid ...]

Adapted from /home/rebecca/gptoss-120b-distill-20261007/run.py (same resumable layout: responses/<uid>.json, run.log,
status.json in the model directory). Differences: free service, so no cost or budget; reasoning is read from either
`reasoning` or `reasoning_content` deltas; every failed attempt is kept in the saved record (`errors`); 429s wait for
x-ratelimit-reset / Retry-After; rate-limit headers are recorded.

Resumable: a prompt whose responses/<uid>.json has status "ok" is skipped; anything else is retried.
Transient failures (429, 5xx, network, mid-stream errors, finish_reason in api.retry_finish_reasons) retry with
backoff and no attempt cap (NRP fair-use page: retry with increasing intervals).
Blocking failures (400, 401, 402, 403, 404, 422) stop this model's run and are written to status.json.
Workers: manifest serving_limits.workers (NRP per-user concurrency and the 35%-of-context rule).
Key: the variable named by manifest api.key_env (from a systemd EnvironmentFile line NAME=...).
"""
import hashlib, json, os, random, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

args = sys.argv[1:]
if not args:
    sys.exit(__doc__)
P = Path(args.pop(0)).resolve()
only = set()
while args:
    a = args.pop(0)
    if a == "--uids-file":
        only |= {l.strip() for l in open(args.pop(0)) if l.strip()}
    else:
        only.add(a)

BLOCKING = {400, 401, 402, 403, 404, 422}
# The NRP gateway closes any request at 1200 s (observed 2026-10-22: two models' streams broke at 1201.3 s). A stream
# that breaks at or after GATEWAY_CUT_S is saved as a completed, truncated sample (finish_reason "gateway_timeout",
# partial text kept) and not retried: the request is seeded, so a retry regenerates the same over-long trace.
GATEWAY_CUT_S = 1190
RUN_PY_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
KEEP_HEADERS = re.compile(r"^(x-ratelimit-.*|retry-after|x-envoy-upstream-service-time)$", re.I)
manifest = json.loads((P / "manifest.json").read_text())
manifest_sha = hashlib.sha256((P / "manifest.json").read_bytes()).hexdigest()
REQ = manifest["request"]
API = manifest["api"]
URL = API["base_url"] + API["path"]
RETRY_FINISH = set(API["retry_finish_reasons"])
REASONING_FIELDS = API["reasoning_fields"]
WORKERS = manifest["serving_limits"]["workers"]
prompts = [json.loads(l) for l in open(P / "prompts.jsonl")]
if only:
    prompts = [p for p in prompts if p["uid"] in only]


def api_key():
    k = os.environ.get(API["key_env"], "").strip()
    if not k:
        sys.exit(f"No API key: ${API['key_env']} is unset. An EnvironmentFile needs a line of the form {API['key_env']}=...")
    return k


KEY = api_key()
lock = threading.Lock()
stop = threading.Event()
stats = {"model": REQ["model"], "started_at": time.time(), "workers": WORKERS, "attempts": 0, "transient_errors": 0,
         "last_error": None, "blocker": None, "in_flight": [], "completed_this_session": 0,
         "last_progress_at": None, "failures_since_progress": 0}


def atomic_write(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1))
    os.replace(tmp, path)


def log(msg):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
    with lock:
        with open(P / "run.log", "a") as f:
            f.write(line + "\n")
    print(line, flush=True)


def load(uid):
    try:
        return json.loads((P / "responses" / f"{uid}.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def done(uid):
    return load(uid).get("status") == "ok"


def write_status(phase):
    ok = sum(done(p["uid"]) for p in prompts)
    with lock:
        s = dict(stats, phase=phase, heartbeat=time.time(), total=len(prompts), completed=ok,
                 manifest_sha256=manifest_sha, pid=os.getpid())
    atomic_write(P / "status.json", s)


class Blocker(Exception):
    pass


class RateLimited(Exception):
    def __init__(self, msg, wait):
        super().__init__(msg)
        self.wait = wait


def rate_wait(headers):
    for k in ("retry-after", "x-ratelimit-reset"):
        v = headers.get(k)
        if v:
            try:
                x = float(re.sub(r"[^\d.]", "", v))
                return x - time.time() if x > 1e9 else x  # epoch seconds or seconds-from-now
            except ValueError:
                pass
    return None


def call(prompt):
    body = dict(REQ)
    body["messages"] = [{"role": "user", "content": prompt["prompt"]}]
    headers = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}
    t0 = time.time()
    with requests.post(URL, headers=headers, json=body, stream=True, timeout=(30, 900)) as r:
        hdrs = {k: v for k, v in r.headers.items() if KEEP_HEADERS.match(k)}
        if r.status_code != 200:
            text = r.text[:2000]
            if r.status_code in BLOCKING:
                raise Blocker(f"HTTP {r.status_code}: {text}")
            if r.status_code == 429:
                raise RateLimited(f"HTTP 429: {text} headers={hdrs}", rate_wait(r.headers))
            raise RuntimeError(f"HTTP {r.status_code}: {text}")
        content, reasoning = [], []
        out = {"finish_reason": None, "stop_reason": None, "usage": None, "id": None, "model": None,
               "system_fingerprint": None, "reasoning_field": None, "response_headers": hdrs}
        first_token_at = None
        n_chunks = 0
        try:
            # Split on raw bytes, then decode UTF-8 (see the gpt-oss pilot's run.py for why).
            for raw in r.iter_lines(decode_unicode=False):
                raw = raw.decode("utf-8")
                if not raw or raw.startswith(":") or not raw.startswith("data: "):
                    continue
                data = raw[6:]
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if "error" in chunk:
                    raise RuntimeError(f"stream error: {json.dumps(chunk['error'])[:1000]}")
                for k in ("id", "model", "system_fingerprint"):
                    out[k] = out[k] or chunk.get(k)
                if chunk.get("usage"):
                    out["usage"] = chunk["usage"]
                for ch in chunk.get("choices", []):
                    n_chunks += 1
                    d = ch.get("delta") or {}
                    if d.get("content"):
                        content.append(d["content"]); first_token_at = first_token_at or time.time()
                    for f in REASONING_FIELDS:
                        if d.get(f):
                            reasoning.append(d[f]); out["reasoning_field"] = f
                            first_token_at = first_token_at or time.time()
                            break
                    if ch.get("finish_reason"):
                        out["finish_reason"] = ch["finish_reason"]
                        out["stop_reason"] = ch.get("stop_reason")
        except (requests.exceptions.ChunkedEncodingError, requests.exceptions.ConnectionError) as e:
            if out["finish_reason"] is None and time.time() - t0 >= GATEWAY_CUT_S:
                t1 = time.time()
                out.update(finish_reason="gateway_timeout", stream_error=f"{type(e).__name__}: {str(e)[:300]}",
                           content="".join(content), reasoning="".join(reasoning), n_stream_chunks=n_chunks,
                           started_at=t0, latency_s=round(t1 - t0, 2),
                           time_to_first_token_s=round(first_token_at - t0, 2) if first_token_at else None)
                return out
            raise
    if out["finish_reason"] is None:
        raise RuntimeError("stream ended without finish_reason")
    if out["finish_reason"] in RETRY_FINISH:
        raise RuntimeError(f"server cut the response short: finish_reason={out['finish_reason']}")
    t1 = time.time()
    out.update(content="".join(content), reasoning="".join(reasoning), n_stream_chunks=n_chunks,
               started_at=t0, latency_s=round(t1 - t0, 2),
               time_to_first_token_s=round(first_token_at - t0, 2) if first_token_at else None)
    return out


def work(prompt):
    uid = prompt["uid"]
    path = P / "responses" / f"{uid}.json"
    prev = load(uid)
    errors = prev.get("errors", [])
    attempt = prev.get("attempt", 0)
    while not stop.is_set():
        attempt += 1
        with lock:
            stats["attempts"] += 1
            stats["in_flight"].append(uid)
        t0 = time.time()
        try:
            res = call(prompt)
            now = time.time()
            rec = {"uid": uid, "status": "ok", "dataset": prompt["dataset"], "attempt": attempt, "errors": errors,
                   "completed_at": now, "manifest_sha256": manifest_sha, "run_py_sha256": RUN_PY_SHA, "request": REQ,
                   "stream_decoding": "bytes-then-utf8", **res}
            atomic_write(path, rec)
            u = res.get("usage") or {}
            with lock:
                stats["completed_this_session"] += 1
                stats["last_progress_at"] = now
                stats["failures_since_progress"] = 0
            log(f"ok {uid} finish={res['finish_reason']} model={res['model']} prompt_tokens={u.get('prompt_tokens')} "
                f"out_tokens={u.get('completion_tokens')} reasoning_tokens={(u.get('completion_tokens_details') or {}).get('reasoning_tokens')} "
                f"reasoning_chars={len(res['reasoning'])} content_chars={len(res['content'])} field={res['reasoning_field']} "
                f"ttft={res['time_to_first_token_s']}s latency={res['latency_s']}s attempt={attempt}")
            return
        except Blocker as e:
            with lock:
                stats["blocker"] = f"{uid}: {e}"
            errors.append({"attempt": attempt, "at": time.time(), "elapsed_s": round(time.time() - t0, 2), "error": str(e)[:1000], "blocking": True})
            atomic_write(path, {"uid": uid, "status": "error", "attempt": attempt, "errors": errors, "at": time.time()})
            log(f"BLOCKER {uid}: {e}")
            stop.set()
            return
        except Exception as e:  # transient: network, 429, 5xx, stream errors
            msg = f"{type(e).__name__}: {str(e)[:500]}"
            errors.append({"attempt": attempt, "at": time.time(), "elapsed_s": round(time.time() - t0, 2), "error": msg})
            with lock:
                stats["transient_errors"] += 1
                stats["failures_since_progress"] += 1
                stats["last_error"] = f"{uid} attempt {attempt}: {msg}"
            atomic_write(path, {"uid": uid, "status": "error", "attempt": attempt, "errors": errors, "at": time.time()})
            delay = min(300, 10 * 2 ** min(attempt - 1, 5)) * (0.5 + random.random())
            if isinstance(e, RateLimited) and e.wait is not None:
                delay = max(delay, min(600, e.wait + 1))
            log(f"retry {uid} attempt={attempt} in {delay:.0f}s: {msg}")
            stop.wait(delay)
        finally:
            with lock:
                if uid in stats["in_flight"]:
                    stats["in_flight"].remove(uid)


def heartbeat():
    # A failed write (e.g. ENOSPC: the disk filled briefly on 2026-10-23 ~03:34 and killed this thread in two runs)
    # must not stop the heartbeat for the rest of the run.
    while not stop.wait(30):
        try:
            write_status("running")
        except Exception as e:
            try:
                log(f"heartbeat write failed: {type(e).__name__}: {e}")
            except Exception:
                pass


if __name__ == "__main__":
    todo = [p for p in prompts if not done(p["uid"])]
    log(f"start: {len(todo)} of {len(prompts)} to run, model={REQ['model']} workers={WORKERS} "
        f"max_tokens={REQ['max_tokens']} manifest={manifest_sha[:12]}")
    write_status("running")
    threading.Thread(target=heartbeat, daemon=True).start()
    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(work, todo))
    blocked = stats["blocker"] is not None
    stop.set()
    remaining = sum(not done(p["uid"]) for p in prompts)
    write_status("blocked" if blocked else ("complete" if remaining == 0 else "incomplete"))
    log(f"end: remaining={remaining} blocker={stats['blocker']}")
    sys.exit(2 if blocked else (0 if remaining == 0 else 1))
