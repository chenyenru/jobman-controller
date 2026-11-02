"""One short request per model with optional chat_template_kwargs, to check whether a reasoning stream appears.
  python3 probe_thinking.py <model> '<chat_template_kwargs JSON or "">' ; writes probes/thinking-<model>-<tag>.json"""
import json, os, sys, time
import requests
model, kw = sys.argv[1], sys.argv[2]
body = {"model": model, "messages": [{"role": "user", "content": "What is 17*23? Put the final answer in \\boxed{}."}],
        "max_tokens": 2048, "temperature": 1.0, "top_p": 0.95}
if kw:
    body["chat_template_kwargs"] = json.loads(kw)
t0 = time.time()
r = requests.post("https://ellm.nrp-nautilus.io/v1/chat/completions", json=body, timeout=(30, 300),
                  headers={"Authorization": f"Bearer {os.environ['NRP_API_KEY']}"})
d = r.json() if r.ok else {"error": r.text[:1000]}
msg = (d.get("choices") or [{}])[0].get("message", {})
out = {"model": model, "kwargs": kw, "http": r.status_code, "latency_s": round(time.time() - t0, 1), "usage": d.get("usage"),
       "served": d.get("model"), "reasoning_len": len(msg.get("reasoning") or msg.get("reasoning_content") or ""),
       "content_head": (msg.get("content") or "")[:200], "error": d.get("error")}
tag = "default" if not kw else "kw"
open(f"probes/thinking-{model}-{tag}.json", "w").write(json.dumps({**out, "message": msg}, indent=1))
print(json.dumps(out))
