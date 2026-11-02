"""Build the response viewer's data files: viewer/data/index.json (everything but reasoning) and
viewer/data/reasoning-<domain>.json (reasoning traces, fetched on demand)."""
import json
from pathlib import Path

P = Path(__file__).parent
OUT = P / "viewer" / "data"
OUT.mkdir(parents=True, exist_ok=True)
CLIP = 1500

prompts = [json.loads(l) for l in open(P / "prompts.jsonl")]
gold = {json.loads(l)["uid"]: json.loads(l) for l in open(P / "data" / "gold.jsonl")}
results = {json.loads(l)["uid"]: json.loads(l) for l in open(P / "results.jsonl")}
judge = {}
for f in (P / "judge").glob("*.json"):
    j = json.loads(f.read_text())
    judge[j["uid"]] = {"verdict": j["verdict"], "reason": j.get("reason")}


def clip(s, n=CLIP):
    s = s if isinstance(s, str) else json.dumps(s, ensure_ascii=False)
    return s if len(s) <= n else s[:n] + f"\n… ({len(s) - n:,} more characters)"


def gold_view(g):
    gr, gd = g["grader"], g["gold"]
    if gr == "math":
        return {"label": "Reference answer", "text": gd["answer"]}
    if gr == "mcq_letter":
        return {"label": "Answer key", "text": gd["letter"]}
    if gr == "unscramble":
        return {"label": "Gold order", "text": gd["ground_truth"]}
    if gr == "cop_s1":
        return {"label": "Executed output", "text": clip(gd["output"])}
    if gr == "cop_s2":
        return {"label": "Executed output (JSON)", "text": clip(json.dumps(gd["code_output"], ensure_ascii=False, indent=1))}
    if gr == "reasoning_gym":
        return {"label": f"reasoning-gym answer ({gd['task']})", "text": clip(gd["answer"])}
    if gr == "code_stdio":
        t = gd["tests"]
        first = t[0] if t else {"input": "", "output": ""}
        return {"label": f"{len(t)} stdin/stdout tests (first shown)",
                "text": "Input:\n" + clip(first["input"], 600) + "\n\nExpected output:\n" + clip(first["output"], 600)}
    if gr == "ifeval":
        import ast
        spec = ast.literal_eval(gd["ground_truth"])[0]
        lines = [f"{i}  {json.dumps({k: v for k, v in (kw or {}).items() if v is not None}, ensure_ascii=False)}"
                 for i, kw in zip(spec["instruction_id"], spec["kwargs"])]
        return {"label": f"{len(lines)} IFEvalG constraints", "text": "\n".join(lines)}
    if gr == "autoif":
        return {"label": f"{len(gd['eval_funcs'])} AutoIF check functions", "text": clip("\n\n".join(gd["eval_funcs"]), 4000)}
    if gr == "ungraded":
        return {"label": "Textbook reference answer", "text": gd["reference_answer"]}
    return {"label": "Gold", "text": clip(gd)}


def status(r, j):
    if r["graded"]:
        return "correct" if r["correct"] else "incorrect"
    if j:
        return "judge-" + j["verdict"]
    return "ungraded"


index, traces = [], {}
for p in prompts:
    u = p["uid"]
    resp = json.loads((P / "responses" / f"{u.replace('/', '__')}.json").read_text())
    r = results[u]
    j = judge.get(u)
    usage = resp.get("usage") or {}
    detail = {k: v for k, v in (r.get("detail") or {}).items() if k not in ("stderr",)}
    if r.get("detail", {}).get("stderr"):
        detail["stderr"] = r["detail"]["stderr"][-300:]
    index.append({
        "uid": u, "domain": p["domain"], "dataset": p["dataset"], "grader": gold[u]["grader"],
        "status": status(r, j), "prompt": p["prompt"], "answer": resp.get("content") or "",
        "gold": gold_view(gold[u]), "detail": detail, "judge": j,
        "grading_error": r.get("grading_error"), "finish": resp.get("finish_reason"),
        "out_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "latency_s": resp.get("latency_s"), "cost": resp.get("cost_usd_est"),
    })
    traces.setdefault(p["domain"], {})[u] = resp.get("reasoning") or ""

summary = json.loads((P / "summary.json").read_text())
manifest = json.loads((P / "manifest.json").read_text())
meta = {"model": manifest["model"]["served_as"], "request": manifest["request"], "graded_at": summary["graded_at"],
        "results": summary["results"], "judge_n": len(judge),
        "judge_correct": sum(j["verdict"] == "correct" for j in judge.values())}
(OUT / "index.json").write_text(json.dumps({"meta": meta, "items": index}, ensure_ascii=False, separators=(",", ":")))
for d, t in traces.items():
    (OUT / f"reasoning-{d}.json").write_text(json.dumps(t, ensure_ascii=False, separators=(",", ":")))
for f in sorted(OUT.iterdir()):
    print(f.name, round(f.stat().st_size / 1e6, 2), "MB")
