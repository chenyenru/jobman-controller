"""Compare models: reads models/<model>/{manifest.json,responses/,results.jsonl} (results.jsonl from that directory's
grade.py) plus the two 2026-10-07 pilots, and writes comparison.json and comparison.md.

Latency is the successful attempt's wall-clock time (request sent to end of stream). Busy-time throughput is
completed traces / union of [request sent, completed] intervals, so gaps between sessions are not counted; the
steady-state figure is workers * 3600 / mean latency. Truncated = finish_reason "length" (max_tokens) or
"gateway_timeout" (NRP closes requests at 1200 s; run.py keeps the partial text and does not retry). Reasoning tokens: the server's
usage.completion_tokens_details.reasoning_tokens when reported (and not 0 alongside reasoning text), else
completion_tokens x reasoning share of characters (marked "est"). Gateway-cut traces have no usage record; their
completion tokens are estimated as stream chunks / the model's median chunks-per-token ratio and included in the
token and decode-speed statistics (count in completion_tokens_estimated_for_timeouts).
"""
import json, statistics as st, sys, time
from collections import Counter
from pathlib import Path

P = Path(__file__).parent
PILOTS = {"gpt-oss-120b @OpenRouter (pilot)": Path("/home/rebecca/gptoss-120b-distill-20261007"),
          "DeepSeek-V4.1-Flash @DeepSeek API (pilot)": Path("/home/rebecca/deepseek-v41-flash-distill-20261007")}


def q(xs, p):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def busy_hours(spans):
    spans = sorted(s for s in spans if s[0] and s[1])
    total, cur = 0.0, None
    for a, b in spans:
        if cur and a <= cur[1]:
            cur[1] = max(cur[1], b)
        else:
            if cur:
                total += cur[1] - cur[0]
            cur = [a, b]
    if cur:
        total += cur[1] - cur[0]
    return total / 3600


def model_stats(d, workers=None):
    resp = {}
    for f in (d / "responses").glob("*.json"):
        try:
            r = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        resp[r["uid"]] = r
    graded = {}
    if (d / "results.jsonl").exists():
        for l in open(d / "results.jsonl"):
            r = json.loads(l)
            if r.get("status") == "graded":
                graded[r["uid"]] = r
    # stream chunks per completion token (stable per server: ~1, or ~0.56 with multi-token speculative steps); used to
    # estimate the length of gateway-cut traces, which end without a usage record
    ratios = sorted(r["n_stream_chunks"] / r["usage"]["completion_tokens"] for r in resp.values()
                    if r.get("status") == "ok" and (r.get("usage") or {}).get("completion_tokens") and r.get("n_stream_chunks"))
    chunk_ratio = ratios[len(ratios) // 2] if ratios else None
    out = {"chunk_per_token_median": chunk_ratio}
    for ds in ("deepscaler", "sim2reason", "all"):
        ok = [r for r in resp.values() if r.get("status") == "ok" and (ds == "all" or r["dataset"] == ds)]
        g = [graded[r["uid"]] for r in ok if r["uid"] in graded]
        lat = [r["latency_s"] for r in ok]
        comp, prm, rtok, est = [], [], [], False
        rates = []
        n_tok_est = 0
        for r in ok:
            u = r.get("usage") or {}
            c = u.get("completion_tokens")
            if c is None and r.get("finish_reason") == "gateway_timeout" and chunk_ratio:
                c = round(r["n_stream_chunks"] / chunk_ratio)  # no usage chunk arrives before the 1200 s cut
                n_tok_est += 1
            comp.append(c); prm.append(u.get("prompt_tokens"))
            rt = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
            nr, nc = len(r.get("reasoning") or ""), len(r.get("content") or "")
            if (rt is None or (rt == 0 and nr)) and c is not None:  # NRP gpt-oss reports 0 alongside a reasoning stream
                rt = round(c * nr / (nr + nc)) if nr + nc else 0
                est = True
            rtok.append(rt)
            ttft = r.get("time_to_first_token_s") or 0
            if c and r["latency_s"] - ttft > 0:
                rates.append(c / (r["latency_s"] - ttft))
        errs = [e for r in resp.values() for e in r.get("errors", [])]
        lost_s = sum(e.get("elapsed_s") or 0 for e in errs)
        kinds = Counter(e["error"].split(":")[0] + (":" + e["error"].split()[1] if e["error"].startswith("RuntimeError: HTTP") else "")
                        for e in errs)
        n = len(ok)
        mean_lat = st.mean(lat) if lat else None
        bh = busy_hours([(r.get("started_at") or (r["completed_at"] - r["latency_s"]), r["completed_at"]) for r in ok])
        out[ds] = {
            "completed": n,
            "graded": len(g),
            "correct": sum(r["correct"] for r in g),
            "accuracy": round(sum(r["correct"] for r in g) / len(g), 4) if g else None,
            "extraction_failures": sum(r["extraction_failure"] for r in g),
            "truncated": sum(r.get("finish_reason") in ("length", "gateway_timeout") for r in ok),
            "truncated_length": sum(r.get("finish_reason") == "length" for r in ok),
            "gateway_timeouts": sum(r.get("finish_reason") == "gateway_timeout" for r in ok),
            "grading_timeouts": sum(bool(r.get("timeout")) for r in g),
            "latency_s_median": q(lat, .5), "latency_s_p90": q(lat, .9), "latency_s_mean": mean_lat,
            "ttft_s_median": q([r.get("time_to_first_token_s") for r in ok], .5),
            "decode_tok_per_s_median": q(rates, .5),
            "prompt_tokens_mean": st.mean([x for x in prm if x is not None]) if any(x is not None for x in prm) else None,
            "completion_tokens_mean": st.mean([x for x in comp if x is not None]) if any(x is not None for x in comp) else None,
            "completion_tokens_median": q(comp, .5), "completion_tokens_p90": q(comp, .9),
            "completion_tokens_max": max([x for x in comp if x is not None], default=None),
            "completion_tokens_estimated_for_timeouts": n_tok_est,
            "reasoning_tokens_mean": st.mean([x for x in rtok if x is not None]) if any(x is not None for x in rtok) else None,
            "reasoning_tokens_estimated": est,
            "busy_hours": bh, "traces_per_hour_busy": n / bh if bh else None,
            "traces_per_hour_steady": (workers * 3600 / mean_lat) if (workers and mean_lat) else None,
            "served_models": sorted({str(r.get("model")) for r in ok}),
            "reasoning_fields": sorted({str(r.get("reasoning_field")) for r in ok}) if ok and "reasoning_field" in ok[0] else None,
            "empty_reasoning": sum(not (r.get("reasoning") or "").strip() for r in ok),
            "think_tags_in_content": sum("<think>" in (r.get("content") or "") or "</think>" in (r.get("content") or "") for r in ok),
            "retry_attempts": len(errs) if ds == "all" else None,
            "generation_seconds_lost_to_retries": round(lost_s) if ds == "all" else None,
            "responses_with_retries": sum(bool(r.get("errors")) for r in resp.values()) if ds == "all" else None,
            "error_kinds": dict(kinds) if ds == "all" else None,
            "pending_or_failed": sum(r.get("status") != "ok" for r in resp.values()) if ds == "all" else None,
        }
    return out


def fmt(x, nd=0):
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:,.{nd}f}"
    return f"{x:,}"


if __name__ == "__main__":
    rows = {}
    for d in sorted((P / "models").iterdir()):
        if not (d / "manifest.json").exists():
            continue
        m = json.loads((d / "manifest.json").read_text())
        status = json.loads((d / "status.json").read_text()) if (d / "status.json").exists() else {}
        rows[d.name] = {"hf_id": m["model"]["hf_id"], "max_tokens": m["request"]["max_tokens"],
                        "workers": m["serving_limits"]["workers"], "context": m["serving_limits"]["context"],
                        "phase": status.get("phase"), "blocker": status.get("blocker"),
                        "stats": model_stats(d, m["serving_limits"]["workers"])}
    for name, d in PILOTS.items():
        m = json.loads((d / "manifest.json").read_text())
        rows[name] = {"hf_id": m["model"].get("hf_id"), "max_tokens": m["request"]["max_tokens"], "workers": None,
                      "context": None, "phase": "complete", "blocker": None, "stats": model_stats(d)}
    (P / "comparison.json").write_text(json.dumps(rows, indent=1))

    def table(names):
        L = ["| model | served weights | DeepScaleR | Sim2Reason | extraction failures (DS / S2R) | truncated: max_tokens + 20-min cut "
             "| latency median / p90 (s) | tokens per sample: mean / median / p90 | reasoning tokens mean | decode tok/s "
             "| workers × max_tokens | traces/h | retries (generation lost) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for name in names:
            r = rows[name]
            a, ds, sm = r["stats"]["all"], r["stats"]["deepscaler"], r["stats"]["sim2reason"]
            acc = lambda s: f"{s['correct']}/{s['graded']}" if s["graded"] else "–"
            served = ", ".join(x.split("/")[-1] for x in a["served_models"]) or (r["hf_id"] or "?")
            trunc = f"{a['truncated_length']} + {a['gateway_timeouts']}"
            lost = a["generation_seconds_lost_to_retries"] or 0
            L.append(f"| {name} | {served} | {acc(ds)} | {acc(sm)} | {ds['extraction_failures']} / {sm['extraction_failures']} | {trunc} | "
                     f"{fmt(a['latency_s_median'])} / {fmt(a['latency_s_p90'])} | "
                     f"{fmt(a['completion_tokens_mean'])} / {fmt(a['completion_tokens_median'])} / {fmt(a['completion_tokens_p90'])} | "
                     f"{fmt(a['reasoning_tokens_mean'])}{' est' if a['reasoning_tokens_estimated'] else ''} | {fmt(a['decode_tok_per_s_median'])} | "
                     f"{r['workers'] or '–'} × {fmt(r['max_tokens'])} | {fmt(a['traces_per_hour_busy'], 1) if r['workers'] else '–'} | "
                     f"{a['retry_attempts'] if a['retry_attempts'] is not None else '–'}{f' ({lost / 3600:.1f} h)' if lost else ''} |")
        return "\n".join(L)

    full = [n for n in rows if rows[n]["workers"] and rows[n]["stats"]["all"]["completed"] > 5]
    smoke = [n for n in rows if rows[n]["workers"] and rows[n]["stats"]["all"]["completed"] <= 5]
    pil = [n for n in rows if not rows[n]["workers"]]
    order = ["glm-5", "kimi", "deepseek-v4-flash", "minimax-m2", "qwen3", "qwen3-small", "gpt-oss", "gemma", "gemma-small", "gemma-small-e4b"]
    full = [n for n in order if n in full] + [n for n in full if n not in order]
    body = (f"Generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} by aggregate.py.\n\n"
            "### Full runs (200 prompts: 100 DeepScaleR + 100 Sim2Reason) and the 2026-10-07 pilots\n\n"
            + table(full + pil) +
            "\n\n### Duplicate aliases (5-prompt smoke only; same served weights as a model above)\n\n" + table(smoke) + "\n")
    out = P / "comparison.md"
    text = out.read_text() if out.exists() else ""
    a_, b_ = "<!-- table:start -->", "<!-- table:end -->"
    if a_ in text and b_ in text:
        text = text[:text.index(a_) + len(a_)] + "\n" + body + text[text.index(b_):]
    else:
        text = a_ + "\n" + body + b_ + "\n"
    out.write_text(text)
    print(body)
