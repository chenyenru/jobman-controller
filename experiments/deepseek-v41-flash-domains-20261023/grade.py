"""Grade responses/<uid>.json against data/gold.jsonl with rule-based verifiers. Writes results.jsonl and summary.json.

Only the final message content is graded (reasoning_content is ignored).
Graders:
  math          math-verify: gold parsed from the dataset answer, prediction from the response (last \\boxed{}).
  code_stdio    last ```python block run on every test in a bubblewrap sandbox (no network, 1 GiB address space);
                pass = whitespace-token-equal stdout on all tests; stops at the first failure.
  cop_s1        last JSON object with key "output": string equal to the executed output.
  cop_s2        last JSON object with key "code_output": JSON-equal to the executed output.
  reasoning_gym reasoning-gym score_answer on the text after the last "Final Answer:" (ARC prompts), else the value of the
                last single-field JSON object, else the raw text; pass = score 1.
  unscramble    text inside the last <unscrambled_text> tags equals the gold block order (whitespace-normalized lines).
  ifeval        open-instruct IFEvalG checks for every constraint in ground_truth; pass = all constraints.
  autoif        every eval_funcs evaluate(response) returns True, each run in the sandbox.
  mcq_letter    letter in the last \\boxed{} equals the gold letter.
  ungraded      TextbookReasoning: the last \\boxed{} is recorded, nothing is scored.
"""
import ast, hashlib, json, os, re, subprocess, sys, tempfile, time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

P = Path(__file__).parent
sys.path.insert(0, str(P / "tools"))
VENV_PY = str(P / ".venv" / "bin" / "python")
UV_PY_ROOT = str(Path(os.path.realpath(VENV_PY)).parents[2])  # uv python store (holds the version symlink and the interpreter)
CODE_PY = "/usr/bin/python3"


# ---------------- extraction ----------------
def last_boxed(text):
    i = text.rfind("\\boxed")
    if i < 0:
        i = text.rfind("\\fbox")
        if i < 0:
            return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k]
    return None


def json_objects(text):
    """All top-level JSON objects in text, in order (fenced or bare)."""
    out, dec, i = [], json.JSONDecoder(), 0
    while True:
        i = text.find("{", i)
        if i < 0:
            return out
        try:
            obj, end = dec.raw_decode(text, i)
            if isinstance(obj, dict):
                out.append(obj)
            i = end
        except json.JSONDecodeError:
            i += 1


def last_with_key(text, key):
    for o in reversed(json_objects(text)):
        if key in o:
            return o
    return None


def code_block(text):
    blocks = re.findall(r"```(?:python|py|Python|python3)\s*\n(.*?)```", text, re.S)
    if not blocks:
        blocks = re.findall(r"```\s*\n(.*?)```", text, re.S)
    return blocks[-1] if blocks else None


# ---------------- sandbox ----------------
def bwrap(cmd, stdin, timeout, extra_binds=()):
    args = ["bwrap", "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
            "--symlink", "usr/bin", "/bin", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
            "--unshare-all", "--die-with-parent", "--new-session", "--chdir", "/tmp"]
    for src, dst in extra_binds:
        args += ["--ro-bind", src, dst]
    full = ["prlimit", "--as=1073741824", "--fsize=67108864", "--"] + args + cmd
    try:
        r = subprocess.run(full, input=stdin.encode(), capture_output=True, timeout=timeout)
        return r.returncode, r.stdout.decode(errors="replace"), r.stderr.decode(errors="replace")[-500:]
    except subprocess.TimeoutExpired:
        return "timeout", "", ""


def tokens(s):
    return s.split()


def run_code(code, tests, per_test_timeout):
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "sol.py"
        f.write_text(code)
        for k, t in enumerate(tests):
            rc, out, err = bwrap([CODE_PY, "-I", "/tmp/sol.py"], t["input"], per_test_timeout, [(str(f), "/tmp/sol.py")])
            if rc == "timeout":
                return False, {"failed_test": k, "reason": "timeout"}
            if tokens(out) != tokens(t["output"]):
                return False, {"failed_test": k, "reason": f"rc={rc} wrong answer" if rc == 0 else f"rc={rc}", "stderr": err[-200:]}
    return True, {"tests_passed": len(tests)}


AUTOIF_RUNNER = r'''
import json, sys
src = open("/tmp/f.py").read()
resp = sys.stdin.read()
ns = {}
exec(src, ns)
print(json.dumps(bool(ns["evaluate"](resp))))
'''


def run_autoif(funcs, response):
    res = []
    with tempfile.TemporaryDirectory() as d:
        runner = Path(d) / "run.py"
        runner.write_text(AUTOIF_RUNNER)
        for src in funcs:
            f = Path(d) / "f.py"
            f.write_text(src)
            rc, out, err = bwrap([VENV_PY, "-I", "/tmp/run.py"], response, 20,
                                 [(str(runner), "/tmp/run.py"), (str(f), "/tmp/f.py"), (str(P / ".venv"), str(P / ".venv")), (UV_PY_ROOT, UV_PY_ROOT)])
            res.append(out.strip() == "true")
    return all(res), {"funcs_passed": sum(res), "funcs": len(res)}


# ---------------- graders ----------------
def g_math(content, gold):
    from math_verify import parse, verify
    g = parse("$" + gold["answer"] + "$")
    if not g:
        g = parse(gold["answer"])
    pred = parse(content)
    if not pred:
        return None, {"extracted": None}
    return bool(verify(g, pred)), {"extracted": str(pred[-1])[:200], "gold_parsed": str(g[-1])[:200] if g else None}


def g_code(content, gold):
    code = code_block(content)
    if code is None:
        return None, {"extracted": None}
    tl = gold.get("time_limit_s") or 2.0
    return run_code(code, gold["tests"], per_test_timeout=max(6.0, 3 * tl))


def g_cop_s1(content, gold):
    o = last_with_key(content, "output")
    if o is None:
        return None, {"extracted": None}
    return str(o["output"]) == str(gold["output"]), {"extracted": str(o["output"])[:200]}


def g_cop_s2(content, gold):
    o = last_with_key(content, "code_output")
    if o is None:
        return None, {"extracted": None}
    canon = lambda x: json.dumps(x, sort_keys=True)
    return canon(o["code_output"]) == canon(gold["code_output"]), {"extracted": canon(o["code_output"])[:200]}


def rg_answer(content):
    if "Final Answer:" in content:  # ARC-style prompts: grid after the last "Final Answer:"
        return content.rsplit("Final Answer:", 1)[1].strip().strip("`").strip()
    objs = json_objects(content)
    if objs and len(objs[-1]) == 1:
        v = next(iter(objs[-1].values()))
        if isinstance(v, list) and v and all(isinstance(r, list) for r in v):
            return "\n".join(" ".join(str(c) for c in r) for r in v)
        return v if isinstance(v, str) else json.dumps(v)
    return content.strip()


def g_rg(content, gold, prompt):
    import reasoning_gym as rg
    ans = rg_answer(content)
    ds = rg.create_dataset(gold["task"], size=1, seed=0)
    meta = dict(gold["metadata"])
    for k in ("input", "output"):  # ARC scorers compare tuple grids; JSON round-trip turned them into lists
        if isinstance(meta.get(k), list) and meta[k] and all(isinstance(r, list) for r in meta[k]):
            meta[k] = tuple(tuple(r) for r in meta[k])
    entry = {"question": prompt, "answer": gold["answer"], "metadata": meta}
    score = ds.score_answer(ans, entry)
    return score == 1.0, {"score": score, "extracted": str(ans)[:200]}


def blocks(text):
    return [re.sub(r"\s+", " ", l).strip() for l in text.strip().splitlines() if l.strip()]


def g_unscramble(content, gold):
    m = re.findall(r"<unscrambled_text>(.*?)</unscrambled_text>", content, re.S)
    if not m:
        return None, {"extracted": None}
    pred, ref = blocks(m[-1]), blocks(gold["ground_truth"])
    pos = sum(a == b for a, b in zip(pred, ref)) / max(len(ref), 1)
    return pred == ref, {"block_position_accuracy": round(pos, 4), "n_blocks": len(ref)}


def g_ifeval(content, gold):
    from open_instruct.IFEvalG import instructions_registry as R
    gt = ast.literal_eval(gold["ground_truth"])[0]
    ok = []
    for iid, kw in zip(gt["instruction_id"], gt["kwargs"]):
        kw = {k: v for k, v in (kw or {}).items() if v is not None}
        inst = R.INSTRUCTION_DICT[iid](iid)
        inst.build_description(**kw)
        ok.append(bool(content.strip()) and bool(inst.check_following(content)))
    return all(ok), {"constraints_passed": sum(ok), "constraints": len(ok), "ids": gt["instruction_id"]}


def g_mcq(content, gold):
    b = last_boxed(content)
    if b is None:
        return None, {"extracted": None}
    m = re.search(r"\b([A-J])\b", re.sub(r"\\text\{([^}]*)\}", r"\1", b))
    if not m:
        return None, {"extracted": b[:50]}
    return m.group(1) == gold["letter"], {"extracted": m.group(1)}


def grade_one(item):
    resp, gold, prompt = item
    uid = resp["uid"]
    base = {"uid": uid, "domain": resp.get("domain"), "dataset": resp.get("dataset"), "grader": gold["grader"],
            "finish_reason": resp.get("finish_reason"), "truncated": resp.get("finish_reason") == "length",
            "completion_tokens": (resp.get("usage") or {}).get("completion_tokens"),
            "reasoning_tokens": ((resp.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens"),
            "cost_usd_est": resp.get("cost_usd_est"), "model": resp.get("model")}
    content = resp.get("content") or ""
    g = gold["grader"]
    try:
        if g == "ungraded":
            return {**base, "correct": None, "graded": False, "detail": {"extracted": (last_boxed(content) or "")[:300]}}
        fn = {"math": g_math, "code_stdio": g_code, "cop_s1": g_cop_s1, "cop_s2": g_cop_s2, "unscramble": g_unscramble,
              "ifeval": g_ifeval, "mcq_letter": g_mcq}.get(g)
        if g == "reasoning_gym":
            ok, d = g_rg(content, gold["gold"], prompt)
        elif g == "autoif":
            ok, d = run_autoif(gold["gold"]["eval_funcs"], content)
        else:
            ok, d = fn(content, gold["gold"])
        return {**base, "correct": bool(ok), "graded": True, "extraction_failure": ok is None, "detail": d}
    except Exception as e:
        return {**base, "correct": False, "graded": True, "grading_error": f"{type(e).__name__}: {str(e)[:300]}"}


if __name__ == "__main__":
    golds = {json.loads(l)["uid"]: json.loads(l) for l in open(P / "data" / "gold.jsonl")}
    prompts = {json.loads(l)["uid"]: json.loads(l)["prompt"] for l in open(P / "prompts.jsonl")}
    items = []
    for f in sorted((P / "responses").glob("*.json")):
        r = json.loads(f.read_text())
        if r.get("status") == "ok":
            items.append((r, golds[r["uid"]], prompts[r["uid"]]))
    serial = [i for i in items if i[1]["grader"] in ("math", "reasoning_gym")]  # math-verify uses signal timeouts
    pooled = [i for i in items if i not in serial]
    results = [grade_one(i) for i in serial]
    with ProcessPoolExecutor(int(os.environ.get("GRADE_WORKERS", "4"))) as ex:
        results += list(ex.map(grade_one, pooled))
    results.sort(key=lambda r: r["uid"])
    with open(P / "results.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    agg = defaultdict(lambda: defaultdict(float))
    for r in results:
        for key in (f"{r['domain']}/{r['dataset']}", r["domain"], "all"):
            a = agg[key]
            a["responses"] += 1
            a["graded"] += r["graded"]
            a["correct"] += bool(r["correct"])
            a["truncated"] += r["truncated"]
            a["extraction_failures"] += bool(r.get("extraction_failure"))
            a["grading_errors"] += "grading_error" in r
            a["completion_tokens"] += r["completion_tokens"] or 0
            a["cost_usd_est"] += r["cost_usd_est"] or 0
    total = defaultdict(int)
    for p in prompts:
        d = golds[p]
        total[p.split("-")[0]] += 1
    out = {}
    for k, a in sorted(agg.items()):
        a = dict(a)
        a["accuracy_of_graded"] = round(a["correct"] / a["graded"], 4) if a["graded"] else None
        a["cost_usd_est"] = round(a["cost_usd_est"], 4)
        out[k] = {kk: (int(v) if isinstance(v, float) and v.is_integer() and kk != "cost_usd_est" else v) for kk, v in a.items()}
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    summary = {"graded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "manifest_sha256": sha(P / "manifest.json") if (P / "manifest.json").exists() else None,
               "grader_sha256": sha(__file__), "questions_total": len(prompts), "results": out}
    (P / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: {kk: v[kk] for kk in ("responses", "graded", "correct", "accuracy_of_graded", "truncated", "extraction_failures", "grading_errors", "cost_usd_est")} for k, v in out.items()}, indent=1))
