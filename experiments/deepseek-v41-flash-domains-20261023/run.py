"""Run every prompt in prompts.jsonl once on the DeepSeek API with the request settings in manifest.json.

Off-peak only (OFFPEAK_ONLY=1, default): no request starts during DeepSeek peak hours or within GUARD_MIN minutes
before a peak window (default 30); waiting requests resume automatically when off-peak returns.

Resumable: a prompt with responses/<uid>.json whose status is "ok" is skipped; anything else is retried.
Transient failures (429, 5xx, network, mid-stream errors) retry with backoff and no attempt cap.
A response cut short by the server (finish_reason insufficient_system_resource or aborted) is retried too.
Blocking failures (400, 401, 402, 403, 422) stop the run and are written to status.json for diagnosis.
Key: $DEEPSEEK_API_KEY (e.g. from a systemd EnvironmentFile with the line DEEPSEEK_API_KEY=sk-...).
Cost is estimated from the returned token usage and the manifest's peak/off-peak price table. Once the estimated
total across all saved responses reaches $BUDGET_USD (default 10), no new request starts; in-flight ones finish.
"""
import hashlib, json, os, random, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

P = Path(__file__).parent
WORKERS = int(os.environ.get("WORKERS", "16"))
BUDGET_USD = float(os.environ.get("BUDGET_USD", "20"))  # no new request starts once the estimate (incl. earlier sessions) reaches this
BLOCKING = {400, 401, 402, 403, 422}
RETRY_FINISH = {"insufficient_system_resource", "aborted"}
OFFPEAK_ONLY = os.environ.get("OFFPEAK_ONLY", "1") == "1"
GUARD_MIN = float(os.environ.get("GUARD_MIN", "30"))

manifest = json.loads((P / "manifest.json").read_text())
manifest_sha = hashlib.sha256((P / "manifest.json").read_bytes()).hexdigest()
REQ = manifest["request"]
API = manifest["api"]
URL = API["base_url"] + API["path"]
prompts = [json.loads(l) for l in open(P / "prompts.jsonl")]
only = set(sys.argv[1:])
if only:
    prompts = [p for p in prompts if p["uid"] in only]


def api_key():
    k = os.environ.get(API["key_env"], "").strip()
    if not k:
        sys.exit(f"No API key: ${API['key_env']} is unset. An EnvironmentFile needs a line of the form {API['key_env']}=sk-...")
    return k


KEY = api_key()
lock = threading.Lock()
stop = threading.Event()
stats = {"started_at": time.time(), "attempts": 0, "transient_errors": 0, "last_error": None, "blocker": None,
         "in_flight": [], "completed_this_session": 0, "cost_usd": 0.0}  # cost_usd: estimate for this session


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


def done(uid):
    f = P / "responses" / f"{uid.replace('/', '__')}.json"
    try:
        return json.loads(f.read_text()).get("status") == "ok"
    except (FileNotFoundError, json.JSONDecodeError):
        return False


def write_status(phase):
    ok = sum(done(p["uid"]) for p in prompts)
    with lock:
        s = dict(stats, phase=phase, heartbeat=time.time(), total=len(prompts), completed=ok,
                 manifest_sha256=manifest_sha, pid=os.getpid())
    atomic_write(P / "status.json", s)


class Blocker(Exception):
    pass


def call(prompt):
    body = {k: v for k, v in REQ.items()}
    body["messages"] = [{"role": "user", "content": prompt["prompt"]}]
    headers = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}
    t0 = time.time()
    with requests.post(URL, headers=headers, json=body, stream=True, timeout=(30, 900)) as r:
        if r.status_code != 200:
            text = r.text[:2000]
            if r.status_code in BLOCKING:
                raise Blocker(f"HTTP {r.status_code}: {text}")
            raise RuntimeError(f"HTTP {r.status_code}: {text}")
        content, reasoning = [], []
        out = {"finish_reason": None, "usage": None, "id": None, "model": None, "system_fingerprint": None}
        first_token_at = None
        for raw in r.iter_lines(decode_unicode=True):
            if not raw or raw.startswith(":"):
                continue
            if not raw.startswith("data: "):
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
                d = ch.get("delta", {})
                if d.get("content"):
                    content.append(d["content"]); first_token_at = first_token_at or time.time()
                if d.get("reasoning_content"):
                    reasoning.append(d["reasoning_content"]); first_token_at = first_token_at or time.time()
                if ch.get("finish_reason"):
                    out["finish_reason"] = ch["finish_reason"]
    if out["finish_reason"] is None:
        raise RuntimeError("stream ended without finish_reason")
    if out["finish_reason"] in RETRY_FINISH:
        raise RuntimeError(f"server cut the response short: finish_reason={out['finish_reason']}")
    out.update(content="".join(content), reasoning="".join(reasoning),
               latency_s=round(time.time() - t0, 1),
               time_to_first_token_s=round(first_token_at - t0, 1) if first_token_at else None)
    return out


def estimate_cost(usage, at):
    """USD from token usage at the price tier in force when the response finished."""
    t = time.gmtime(at)
    peak = t.tm_wday < 5 and any(a <= t.tm_hour < b for a, b in API["peak_hours_utc_weekdays"])
    price = API["pricing_usd_per_mtok"]["peak" if peak else "off_peak"]
    u = usage or {}
    cost = (u.get("prompt_cache_hit_tokens", 0) * price["input_cache_hit"]
            + u.get("prompt_cache_miss_tokens", 0) * price["input_cache_miss"]
            + u.get("completion_tokens", 0) * price["output"]) / 1e6
    return round(cost, 6), "peak" if peak else "off_peak"


def prior_cost():
    total = 0.0
    for f in (P / "responses").glob("*.json"):
        try:
            total += float(json.loads(f.read_text()).get("cost_usd_est") or 0)
        except (json.JSONDecodeError, ValueError):
            pass
    return total


def is_peak(at):
    t = time.gmtime(at)
    return t.tm_wday < 5 and any(a <= t.tm_hour < b for a, b in API["peak_hours_utc_weekdays"])


def offpeak_wait():
    """Block while it is peak, or peak starts within GUARD_MIN minutes. Returns False if stopping."""
    while OFFPEAK_ONLY and not stop.is_set():
        now = time.time()
        if not (is_peak(now) or is_peak(now + GUARD_MIN * 60)):
            resumed = False
            with lock:
                if stats.get("waiting_offpeak_since"):
                    stats["waiting_offpeak_since"] = None
                    resumed = True
            if resumed:
                log("peak-hours gate: off-peak, resuming new requests")
            return True
        first = False
        with lock:
            if not stats.get("waiting_offpeak_since"):
                stats["waiting_offpeak_since"] = now
                first = True
        if first:  # log() takes the lock itself, so call it outside
            log(f"peak-hours gate: pausing new requests (UTC {time.strftime('%H:%M', time.gmtime(now))})")
        stop.wait(60)
    return not stop.is_set()


def work(prompt):
    uid = prompt["uid"]
    path = P / "responses" / f"{uid.replace('/', '__')}.json"
    attempt = 0
    while not stop.is_set():
        with lock:
            spent = stats["prior_cost_usd"] + stats["cost_usd"]
            if spent >= BUDGET_USD:
                stats["blocker"] = stats["blocker"] or f"budget reached: estimated ${spent:.2f} >= BUDGET_USD=${BUDGET_USD:.2f}"
                return
        if not offpeak_wait():
            return
        attempt += 1
        with lock:
            stats["attempts"] += 1
            stats["in_flight"].append(uid)
        try:
            res = call(prompt)
            now = time.time()
            cost, tier = estimate_cost(res.get("usage"), now)
            rec = {"uid": uid, "status": "ok", "domain": prompt["domain"], "dataset": prompt["dataset"], "attempt": attempt,
                   "completed_at": now, "manifest_sha256": manifest_sha, "request": REQ,
                   "cost_usd_est": cost, "price_tier": tier, **res}
            atomic_write(path, rec)
            u = res.get("usage") or {}
            with lock:
                stats["completed_this_session"] += 1
                stats["cost_usd"] = round(stats["cost_usd"] + cost, 6)
            log(f"ok {uid} finish={res['finish_reason']} model={res['model']} "
                f"out_tokens={u.get('completion_tokens')} reasoning_tokens={(u.get('completion_tokens_details') or {}).get('reasoning_tokens')} "
                f"cost~${cost} ({tier}) latency={res['latency_s']}s")
            return
        except Blocker as e:
            with lock:
                stats["blocker"] = f"{uid}: {e}"
            log(f"BLOCKER {uid}: {e}")
            stop.set()
            return
        except Exception as e:  # transient: network, 429, 5xx, provider stream errors
            msg = f"{type(e).__name__}: {str(e)[:500]}"
            with lock:
                stats["transient_errors"] += 1
                stats["last_error"] = f"{uid} attempt {attempt}: {msg}"
            atomic_write(path, {"uid": uid, "status": "error", "attempt": attempt, "error": msg, "at": time.time()})
            delay = min(300, 5 * 2 ** min(attempt - 1, 6)) * (0.5 + random.random())
            log(f"retry {uid} attempt={attempt} in {delay:.0f}s: {msg}")
            stop.wait(delay)
        finally:
            with lock:
                if uid in stats["in_flight"]:
                    stats["in_flight"].remove(uid)


def heartbeat():
    while not stop.wait(30):
        write_status("waiting_offpeak" if stats.get("waiting_offpeak_since") and not stats["in_flight"] else "running")


if __name__ == "__main__":
    stats["prior_cost_usd"] = round(prior_cost(), 6)
    stats["budget_usd"] = BUDGET_USD
    todo = [p for p in prompts if not done(p["uid"])]
    random.Random("run-order-seed0").shuffle(todo)  # interleave domains so a partial run (budget/balance) stays balanced
    log(f"start: {len(todo)} of {len(prompts)} to run, workers={WORKERS}, offpeak_only={OFFPEAK_ONLY}, budget=${BUDGET_USD} (prior ${stats['prior_cost_usd']:.2f}), manifest={manifest_sha[:12]}")
    write_status("running")
    hb = threading.Thread(target=heartbeat, daemon=True)
    hb.start()
    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(work, todo))
    blocked = stats["blocker"] is not None
    if blocked and stats["blocker"].startswith("budget reached"):
        log(f"BLOCKER {stats['blocker']}")
    stop.set()
    remaining = sum(not done(p["uid"]) for p in prompts)
    write_status("blocked" if blocked else ("complete" if remaining == 0 else "incomplete"))
    log(f"end: remaining={remaining} blocker={stats['blocker']} session_cost=${stats['cost_usd']:.4f}")
    sys.exit(2 if blocked else (0 if remaining == 0 else 1))
