"""Pin each NRP model's serving limits before building manifests. No generation is requested.

For every model in models.json, send one chat request whose max_tokens exceeds any context window; the backend
rejects it at validation (HTTP 400) and the message states the served context length (vLLM: "maximum context length
is N tokens"). Also records the authenticated /models listing. Writes probes/<model>.json and probes/models.json.
Key: the variable named by models.json endpoint.key_env (from a systemd EnvironmentFile line NAME=...).
"""
import json, os, re, sys, time
from pathlib import Path

import requests

P = Path(__file__).parent
cfg = json.loads((P / "models.json").read_text())
EP = cfg["endpoint"]
KEY = os.environ.get(EP["key_env"], "").strip()
if not KEY:
    sys.exit(f"No API key: ${EP['key_env']} is unset")
H = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}
KEEP_HEADERS = re.compile(r"^(x-ratelimit-.*|retry-after|server|x-envoy-upstream-service-time|x-request-id|content-type)$", re.I)
CTX_PATTERNS = [r"maximum context length is (\d+)", r"max_model_len[^\d]{0,20}(\d+)", r"context length[^\d]{0,40}(\d+)",
                r"maximum (?:allowed )?(?:number of )?tokens[^\d]{0,40}(\d+)"]

(P / "probes").mkdir(exist_ok=True)
r = requests.get(EP["base_url"] + "/models", headers=H, timeout=30)
(P / "probes" / "models.json").write_text(json.dumps({"at": time.time(), "http": r.status_code, "body": r.json() if r.ok else r.text[:2000]}, indent=1))
print("models listing (authenticated):", r.status_code, [m["id"] for m in r.json().get("data", [])] if r.ok else r.text[:300])

for name in sys.argv[1:] or cfg["models"]:
    body = {"model": name, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100_000_000, "stream": False}
    t0 = time.time()
    try:
        r = requests.post(EP["base_url"] + EP["path"], headers=H, json=body, timeout=(30, 120))
        rec = {"model": name, "at": t0, "http": r.status_code, "elapsed_s": round(time.time() - t0, 2),
               "headers": {k: v for k, v in r.headers.items() if KEEP_HEADERS.match(k)}, "body": r.text[:3000]}
    except Exception as e:
        rec = {"model": name, "at": t0, "http": None, "error": f"{type(e).__name__}: {e}"[:1000]}
    ctx = None
    for pat in CTX_PATTERNS:
        m = re.search(pat, rec.get("body", ""), re.I)
        if m:
            ctx = int(m.group(1)); break
    rec["served_context"] = ctx
    (P / "probes" / f"{name}.json").write_text(json.dumps(rec, indent=1))
    print(f"{name}: http={rec['http']} served_context={ctx} body={rec.get('body', rec.get('error', ''))[:300]!r}", flush=True)
    time.sleep(1)
