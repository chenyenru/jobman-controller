"""Grade responses/<uid>.json against prompts.jsonl; writes results.jsonl, summary.json and traces.jsonl.

Run with the DeepScaleR score venv (sympy 1.14, pylatexenc 2.10):
  /home/rebecca/gemma4-base-deepscaler-eval-asia-20261005/score-venv/bin/python grade.py

DeepScaleR: DeepScaleR's RewardMathFn grader (last \\boxed{}, grade_answer_mathd OR grade_answer_sympy).
Sim2Reason: last \\boxed{} parsed to a number, units stripped; symbolic answers are evaluated with the row's
given_variable_mapping. Correct within 5% relative error (Sim2Reason paper). When the gold is 0 or synthetic float
residue (|x| < 1e-9), correct if |pred| <= 1e-6. Each item is graded in a child process with a 10 s limit.
"""
import hashlib, json, math, multiprocessing as mp, re, sys
from pathlib import Path

P = Path(__file__).parent
sys.path.insert(0, "/home/rebecca/gemma4-base-deepscaler-eval-asia-20261005/deepscaler-src")
from rllm.rewards.math_utils.utils import _parse_latex, extract_answer, grade_answer_mathd, grade_answer_sympy  # noqa: E402

import sympy  # noqa: E402
from sympy.parsing.sympy_parser import (convert_xor, implicit_multiplication_application, parse_expr,  # noqa: E402
                                        standard_transformations)

TIMEOUT = 10
REL_TOL, ZERO_TOL, RESIDUE = 0.05, 1e-6, 1e-9
UNIT_CMDS = r"\\(?:text|mathrm|operatorname|mbox|textrm|unit|si)\s*\{(?:[^{}]|\{[^{}]*\})*\}|\{\\rm\b[^{}]*\}|\\rm\b"
# A trailing remark such as '(about 26.4 h)' or '\text{(about }...' ends the answer.
REMARK = re.compile(r"\\text\{\s*\(|\(\s*(?:\\text\{\s*)?(?:about|approx|i\.e\.|=|\\approx)", re.I)


REFUSAL = re.compile(r"\\(?:ge|le|geq|leq|neq|ne)\b|[<>≥≤]|\b(?:any|indeterminate|insufficient|cannot|undefined|no such|no solution|none)\b", re.I)


def segments(s):
    """Split 'T \\approx 9.52e4 s \\approx 26.44 h' into ['T', '9.52e4 s', '26.44 h'] at top level only:
    an '=' inside braces, as in K_{t=3.18 s}, is part of a subscript, not a separator."""
    s = REMARK.split(s.strip().strip("$"))[0]
    parts, depth, cur, i = [], 0, "", 0
    while i < len(s):
        c = s[i]
        depth += (c == "{") - (c == "}")
        m = re.match(r"\\approx|\\simeq|\\sim\b|=", s[i:]) if depth == 0 else None
        if m:
            parts.append(cur); cur = ""; i += m.end(); continue
        cur += c; i += 1
    parts.append(cur)
    return [x for x in parts if x.strip()]


def strip_units(s):
    s = re.sub(UNIT_CMDS, " ", s)
    s = re.sub(r"\\[Bb]igg?[lr]?", "", s)  # \big/, \bigl[ ... sizing only
    for t in ("\\left", "\\right", "\\,", "\\;", "\\!", "\\:", "\\ ", "~", "{,}", "\\displaystyle"):
        s = s.replace(t, "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("°", "")
    s = re.sub(r"\\(?:times|cdot)\s*10\s*\^\s*\{?\s*([-+−]?\s*\d+)\s*\}?", lambda m: "e" + m.group(1).replace(" ", "").replace("−", "-"), s)
    return s.strip()


def to_number(s, mapping=None):
    """Parse a boxed answer to a float. With 'a = b ≈ c', the first part that parses as a number is used.
    Refusals and inequalities ('any t >= 0', 'insufficient information') give None."""
    if REFUSAL.search(s):
        return None
    for seg in segments(s):
        v = segment_number(seg, mapping)
        if v is not None:
            return v
    return None


def segment_number(s, mapping=None):
    """Parse one segment (no '=' or approx sign) to a float; symbols are substituted from mapping."""
    s = strip_units(s)
    s = re.sub(r"(\d)\s+e([-+]?\d)", r"\1e\2", s)
    m = re.fullmatch(r"([-+]?\s*\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)(.*)", s)
    if m:
        # leftovers of compound units such as kg·m^2/s or \frac{M R}{T^2} (Sim2Reason celestial scenes use units M, R, T)
        rest = re.sub(r"\\(?:cdot|frac|dfrac|tfrac)", " ", m.group(2))
        units_only = not re.search(r"\\", rest) and not re.search(r"\d", re.sub(r"\^\s*\{?-?\d\}?", "", rest))
        if units_only and re.fullmatch(r"[A-Za-zΩμ°/\s\^\-{}·*()\d]*", rest) and (not mapping or not rest.strip()):
            return float(m.group(1).replace(" ", ""))
    expr = _parse_latex(s)
    symbols = {}
    if mapping:
        for k, v in mapping.items():
            name = re.sub(r"[{}\\]", "", k)
            symbols[name] = float(v)
            expr = expr.replace(k, name)
        # LaTeX subscripts like m_{1} come back from pylatexenc as m_1
    try:
        # Keep letters sympy would read as constants/functions (E=e, I=i, N, S, O, Q) as plain symbols: 'E = ...' is a name.
        local = {n: sympy.Symbol(n) for n in ("E", "I", "N", "S", "O", "Q")}
        local.update({n: sympy.Symbol(n) for n in symbols})
        val = parse_expr(expr.replace("^", "**"), local_dict=local,
                         transformations=standard_transformations + (implicit_multiplication_application, convert_xor))
        val = val.subs({sympy.Symbol(n): v for n, v in symbols.items()})
        f = complex(val.evalf())
        if abs(f.imag) > 1e-12 * max(1.0, abs(f.real)):
            return None
        return float(f.real)
    except Exception:
        return None


def grade_deepscaler(text, answer):
    pred = extract_answer(text)
    if pred is None:
        return {"predicted": None, "correct": False, "extraction_failure": True}
    truths = answer if isinstance(answer, list) else [answer]
    processed = [extract_answer(t) if "\\boxed" in str(t) else str(t) for t in truths]
    ok = any(grade_answer_mathd(pred, t) or grade_answer_sympy(pred, t) for t in processed if t is not None)
    return {"predicted": pred, "correct": bool(ok), "extraction_failure": False}


def grade_sim(text, answer, meta):
    pred = extract_answer(text)
    if pred is None:
        return {"predicted": None, "correct": False, "extraction_failure": True}
    gold = float(answer)
    val = to_number(pred, meta.get("given_variable_mapping"))
    if val is None or math.isnan(val):
        return {"predicted": pred, "predicted_value": None, "correct": False, "extraction_failure": True}
    zero_gold = gold == 0 or (meta["split"] != "ipho_numeric_validation" and abs(gold) < RESIDUE)
    ok = abs(val) <= ZERO_TOL if zero_gold else abs(val - gold) <= REL_TOL * abs(gold)
    return {"predicted": pred, "predicted_value": val, "correct": bool(ok), "extraction_failure": False,
            "zero_gold": zero_gold, "rel_error": None if zero_gold else abs(val - gold) / abs(gold)}


def _child(q, p, text):
    q.put(grade_deepscaler(text, p["answer"]) if p["dataset"] == "deepscaler" else grade_sim(text, p["answer"], p["meta"]))


def grade(p, text):
    q = mp.Queue()
    proc = mp.Process(target=_child, args=(q, p, text))
    proc.start()
    proc.join(TIMEOUT)
    if proc.is_alive():
        proc.kill(); proc.join()
        return {"predicted": extract_answer(text), "correct": False, "extraction_failure": False, "timeout": True}
    return q.get()


if __name__ == "__main__":
    manifest_sha = hashlib.sha256((P / "manifest.json").read_bytes()).hexdigest()
    prompts = [json.loads(l) for l in open(P / "prompts.jsonl")]
    results, traces = [], []
    for p in prompts:
        f = P / "responses" / f"{p['uid']}.json"
        r = json.loads(f.read_text()) if f.exists() else {}
        if r.get("status") != "ok":
            results.append({"uid": p["uid"], "dataset": p["dataset"], "status": "missing"})
            continue
        g = grade(p, r["content"])
        u = r.get("usage") or {}
        row = {"uid": p["uid"], "dataset": p["dataset"], "status": "graded", "gold": p["answer"], **g,
               "finish_reason": r["finish_reason"], "truncated": r["finish_reason"] == "length",
               "model": r.get("model"), "completion_tokens": u.get("completion_tokens"),
               "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
               "cost_usd": r.get("cost_usd_est"), "manifest_sha256": manifest_sha}
        results.append(row)
        traces.append({"uid": p["uid"], "dataset": p["dataset"], "correct": g["correct"], "truncated": row["truncated"],
                       "messages": [{"role": "user", "content": p["prompt"]},
                                    {"role": "assistant", "reasoning": r["reasoning"], "content": r["content"]}],
                       "gold": p["answer"], "predicted": g.get("predicted"), "meta": p["meta"]})
    with open(P / "results.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(P / "traces.jsonl", "w") as f:
        for t in traces:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    summary = {"manifest_sha256": manifest_sha, "grader_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "results": {}}
    for ds in ("deepscaler", "sim2reason", "all"):
        rows = [r for r in results if ds == "all" or r["dataset"] == ds]
        g = [r for r in rows if r["status"] == "graded"]
        summary["results"][ds] = {
            "total": len(rows), "graded": len(g), "correct": sum(r["correct"] for r in g),
            "accuracy": round(sum(r["correct"] for r in g) / len(g), 4) if g else None,
            "truncated": sum(r["truncated"] for r in g), "extraction_failures": sum(r["extraction_failure"] for r in g),
            "grading_timeouts": sum(bool(r.get("timeout")) for r in g),
            "completion_tokens": sum(r["completion_tokens"] or 0 for r in g),
            "reasoning_tokens": sum(r["reasoning_tokens"] or 0 for r in g),
            "cost_usd_est": round(sum(float(r["cost_usd"] or 0) for r in g), 4),
            "served_models": sorted({str(r["model"]) for r in g}),
        }
    (P / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
