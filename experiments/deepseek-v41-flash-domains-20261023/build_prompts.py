"""Build 200 questions per domain (math, code, logic, if, science) for DeepSeek V4.1 Flash.

Sampling: for each domain the 200 slots are split evenly across that mixture's datasets that ship a gold answer
or verifier (Nemotron-SFT-ARC-AGI-v1 is skipped: no answers). Within a dataset, candidates are unique problems,
shuffled with random.Random(f"{dataset_key}-seed0"); the first candidates passing the filters below and not
duplicating an earlier pick in the same domain (normalized problem text) are taken.

Outputs: prompts.jsonl (uid, domain, dataset, prompt, meta) and data/gold.jsonl (uid, grader, gold).
"""
import ast, hashlib, json, random, re, sys, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "tools"))
import hfpq  # noqa: E402

hfpq.CACHE = str(Path(__file__).parent / "data" / "cache")
Path(hfpq.CACHE).mkdir(parents=True, exist_ok=True)

P = Path(__file__).parent
BOX = "Please reason step by step, and put your final answer within \\boxed{}."
OSR_PREFIX = "Solve the following problem. Make sure to put the answer (and only answer) inside \\boxed{}.\n\n"
STDIN_NOTE = ("\n\nSolve the problem in Python 3. The program must read from standard input and write to standard "
              "output. Present the complete code in a ```python code block at the end.")
MAX_TESTS_BYTES = 20_000_000  # problems whose stored tests exceed 20 MB are skipped (memory)
QUOTA = {
    "math": [("s1_math", 67), ("s2_math", 67), ("openr1_math", 66)],
    "code": [("cf_cots", 29), ("deepcoder", 29), ("s1_code", 29), ("s1_cop", 29), ("s2_code", 28), ("s2_cop", 28), ("vcp", 28)],
    "logic": [("s2_rg", 67), ("s2_unscramble", 67), ("kalomaze_unscramble", 66)],
    "if": [("if_multi", 100), ("autoif", 100)],
    "science": [("osr2", 100), ("textbook", 100)],
}
REPO = {
    "s1": "PrimeIntellect/SYNTHETIC-1-SFT-Data", "s1_math_parent": "PrimeIntellect/verifiable-math-problems",
    "s1_code_parent": "PrimeIntellect/verifiable-coding-problems",  # prompt/tests now via vcp; kept for provenance
    "s1_cop_parent": "PrimeIntellect/synthetic-code-understanding",
    "s2": "PrimeIntellect/SYNTHETIC-2-SFT-verified", "s2_parent": "PrimeIntellect/SYNTHETIC-2-Base-R1-SFT",
    "openr1": "open-r1/OpenR1-Math-220k", "cf_cots": "open-r1/codeforces-cots", "deepcoder": "agentica-org/DeepCoder-Preview-Dataset",
    "vcp": "open-r1/verifiable-coding-problems-python_decontaminated", "kalomaze": "kalomaze/unscramble-mix-it2",
    "if_multi": "allenai/IF_multi_constraints_upto5", "autoif": "Post-training-Data-Flywheel/AutoIF-instruct-61k-with-funcs",
    "osr2": "nvidia/OpenScienceReasoning-2", "textbook": "MegaScience/TextbookReasoning",
}
OSR2_URL = "https://huggingface.co/datasets/nvidia/OpenScienceReasoning-2/resolve/{sha}/train/OpenScienceReasoning-2.parquet"

md5 = lambda s: hashlib.md5(s.encode()).hexdigest()


def jl(x):
    """Parse a JSON string, falling back to a Python literal (PrimeIntellect parents store dict reprs)."""
    if not isinstance(x, str):
        return x
    try:
        return json.loads(x)
    except json.JSONDecodeError:
        return ast.literal_eval(x)
WRAP = re.compile(r"solve the following coding problem using the programming language \w+:|the input will be (given via )?stdin.*$|"
                  r"now solve the problem.*$|write python code to solve the problem.*$", re.S | re.I)


def norm(text):
    t = WRAP.sub(" ", text.lower())
    return md5(re.sub(r"[^a-z0-9]+", "", t)[:3000])


def shuffled(keys, name):
    keys = sorted(keys)
    random.Random(f"{name}-seed0").shuffle(keys)
    return keys


def revision(repo):
    def get():
        with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}", timeout=60) as r:
            return json.load(r)["sha"]
    return hfpq._retry(get)


def log(*a):
    print(*a, flush=True)


picked, gold, seen = [], [], {}


def take(domain, name, n, candidates):
    """candidates: iterator of (uid_suffix, prompt, grader, gold, meta). Takes the first n non-duplicates."""
    got = 0
    for sfx, prompt, grader, g, meta in candidates:
        h = norm(prompt)
        if h in seen.setdefault(domain, set()):
            continue
        seen[domain].add(h)
        uid = f"{domain}-{name}-{sfx}"
        picked.append({"uid": uid, "domain": domain, "dataset": name, "prompt": prompt, "meta": meta})
        gold.append({"uid": uid, "grader": grader, "gold": g})
        got += 1
        if got == n:
            break
    assert got == n, f"{name}: only {got} of {n}"
    log(f"{domain}/{name}: {got}")


def ensure_box(p):
    return p if "\\boxed" in p else p.rstrip() + "\n\n" + BOX


# ---------- SYNTHETIC-1: problem ids per task type ----------
def s1_ids():
    ids = {"verifiable_math": set(), "verifiable_code": set(), "code_output_prediction": set()}
    for *_, r in hfpq.column(REPO["s1"], ["problem_id", "task_type"]):
        if r["task_type"] in ids:
            ids[r["task_type"]].add(r["problem_id"])
    log("s1 ids", {k: len(v) for k, v in ids.items()})
    return ids


def locate(repo, key_col, wanted):
    loc = {}
    for fi, rg, i, r in hfpq.column(repo, [key_col]):
        if r[key_col] in wanted:
            loc[r[key_col]] = (fi, rg, i)
    return loc


def s1_math(ids):
    cand = shuffled(ids["verifiable_math"], "s1_math")[:400]
    loc = locate(REPO["s1_math_parent"], "problem_id", set(cand))
    rows = hfpq.rows(REPO["s1_math_parent"], [loc[c] for c in cand if c in loc], ["problem_id", "prompt", "verification_info", "source"])
    by = {r["problem_id"]: r for r in rows.values()}
    for pid in cand:
        r = by.get(pid)
        if not r:
            continue
        gt = jl(r["verification_info"]).get("ground_truth")
        if gt:
            yield pid, r["prompt"], "math", {"answer": gt}, {"problem_id": pid, "source": r["source"]}


def vcp_rows():
    rows = {}
    for fi, rg, i, r in hfpq.column(REPO["vcp"], ["problem_id", "problem", "source"]):
        rows[r["problem_id"]] = ((fi, rg, i), r)
    return rows


def vcp_pick(rows, cand):
    """Yield stdin/stdout problems from open-r1 vcp in candidate order, reading verification_info only for those rows."""
    for s in range(0, len(cand), 40):
        chunk = cand[s:s + 40]
        vi = {loc: r for loc, r in hfpq.rows(REPO["vcp"], [rows[c][0] for c in chunk], ["verification_info"], threads=1).items()}
        for key in chunk:
            loc, r = rows[key]
            tc = (vi.get(loc) or {}).get("verification_info", {}).get("test_cases") or []
            if not tc or any(t.get("type") != "stdin_stdout" for t in tc):
                continue
            prob = r["problem"]
            prompt = prob if "standard input" in prob.lower() or "stdin" in prob.lower() else prob.rstrip() + STDIN_NOTE
            yield key, prompt, "code_stdio", {"tests": [{"input": t["input"], "output": t["output"]} for t in tc]}, \
                {"problem_id": key, "source": r["source"], "n_tests": len(tc), "stdin_note_appended": prompt != prob}


def s1_code(ids, vrows):
    """SYNTHETIC-1 verifiable_code problems that also appear in open-r1 vcp (its Python, decontaminated copy of the same
    parent set); tests come from vcp because the PrimeIntellect parent's test column is too large to stream here."""
    cand = shuffled([k for k in ids["verifiable_code"] if k in vrows], "s1_code")
    yield from vcp_pick(vrows, cand)


def s1_cop(ids):
    cand = shuffled(ids["code_output_prediction"], "s1_cop")
    rows = {r["problem_id"]: r for *_, r in hfpq.column(REPO["s1_cop_parent"], ["problem_id", "prompt", "verification_info", "metadata"])}
    for pid in cand:
        r = rows.get(pid)
        if r:
            gt = jl(r["verification_info"])["ground_truth"]
            yield pid, r["prompt"], "cop_s1", {"output": gt}, {"problem_id": pid, "metadata": jl(r["metadata"] or "{}")}


# ---------- SYNTHETIC-2 ----------
def s2_tables():
    want = {"verifiable_math", "prime_rl_code", "code_output_prediction", "reasoning_gym", "unscramble_sentence"}
    sft = {t: {} for t in want}  # task -> key -> user prompt (key = problem_id or md5(prompt))
    def s2_user_only(r):
        return {"task_type": r["task_type"], "problem_id": r["problem_id"],
                "user": r["messages"][0]["content"] if r["task_type"] in want else None}
    for *_, r in hfpq.column(REPO["s2"], ["task_type", "problem_id", "messages"], reduce=s2_user_only):
        t = r["task_type"]
        if t in want:
            u = r["user"]
            sft[t].setdefault(r["problem_id"] or md5(u), u)
    def s2_base_key(r):
        if r["task_type"] not in want:
            return {"task_type": None, "key": None}
        return {"task_type": r["task_type"], "key": r["problem_id"] or md5(r["prompt"])}
    base = {}  # (task, key) -> parquet location; verification_info is fetched only for picked candidates
    for fi, rg, i, r in hfpq.column(REPO["s2_parent"], ["task_type", "problem_id", "prompt"], reduce=s2_base_key):
        if r["task_type"]:
            base[(r["task_type"], r["key"])] = (fi, rg, i)
    log("s2 sft unique", {k: len(v) for k, v in sft.items()}, "base rows", len(base))
    return sft, base


def s2_iter(sft, base, task, name, batch=60):
    keys = [k for k in shuffled(sft[task], name) if (task, k) in base]
    for s in range(0, len(keys), batch):
        chunk = keys[s:s + batch]
        got = hfpq.rows(REPO["s2_parent"], [base[(task, k)] for k in chunk], ["verification_info", "metadata"], threads=1, max_cell_bytes=MAX_TESTS_BYTES)
        for k in chunk:
            r = got[base[(task, k)]]
            if r is None:
                continue
            yield k, sft[task][k], jl(r["verification_info"]), jl(r["metadata"] or "{}")


def s2_math(sft, base):
    for key, u, vi, meta in s2_iter(sft, base, "verifiable_math", "s2_math"):
        yield key, ensure_box(u), "math", {"answer": vi["ground_truth"]}, {"problem_id": key, "box_instruction_appended": "\\boxed" not in u}


def s2_code(sft, base):
    for key, u, vi, meta in s2_iter(sft, base, "prime_rl_code", "s2_code"):
        tc = jl(vi["test_cases"]) if isinstance(vi["test_cases"], str) else vi["test_cases"]
        if tc.get("fn_name") or not tc.get("inputs"):
            continue
        tests = [{"input": i, "output": o} for i, o in zip(tc["inputs"], tc["outputs"])]
        yield key, u, "code_stdio", {"tests": tests}, {"problem_id": key, "n_tests": len(tests)}


def s2_cop(sft, base):
    for key, u, vi, meta in s2_iter(sft, base, "code_output_prediction", "s2_cop"):
        yield key[:16], u, "cop_s2", {"code_output": vi["code_output"]}, {"prompt_md5": key, **meta}


def s2_rg(sft, base):
    for key, u, vi, meta in s2_iter(sft, base, "reasoning_gym", "s2_rg"):
        yield key[:16], u, "reasoning_gym", {"task": vi["reasoning_gym_dataset"], "answer": vi["ground_truth"], "metadata": meta}, \
            {"prompt_md5": key, "task": vi["reasoning_gym_dataset"]}


def s2_unscramble(sft, base):
    for key, u, vi, meta in s2_iter(sft, base, "unscramble_sentence", "s2_unscramble"):
        yield key, u, "unscramble", {"ground_truth": vi["ground_truth"]}, {"problem_id": key, **meta}


# ---------- open-r1 / agentica / others ----------
def openr1():
    rows = [r for *_, r in hfpq.column(REPO["openr1"], ["uuid", "problem", "answer", "question_type", "source"])]
    by = {f"row{k:06d}": r for k, r in enumerate(rows)}  # uuid has duplicates and nulls, so key on row index
    for key in shuffled(by, "openr1_math"):
        r = by[key]
        if r["question_type"] == "math-word-problem" and (r["answer"] or "").strip():
            yield key, r["problem"].rstrip() + "\n\n" + BOX, "math", {"answer": r["answer"]}, \
                {"row": int(key[3:]), "uuid": r["uuid"], "source": r["source"], "question_type": r["question_type"]}


def cf_cots():
    cfg = "solutions_py_decontaminated"
    light = {}
    for fi, rg, i, r in hfpq.column(REPO["cf_cots"], ["id", "problem_type"], config=cfg):
        if r["problem_type"] == "diff":
            light[r["id"]] = (fi, rg, i)
    cand = shuffled(light, "cf_cots")[:60]
    cols = ["id", "prompt", "time_limit", "public_tests", "private_tests", "generated_tests", "contest_type"]
    rows = {r["id"]: r for r in hfpq.rows(REPO["cf_cots"], [light[c] for c in cand], cols, config=cfg, threads=1).values()}
    for key in cand:
        r = rows[key]
        tests = []
        for f in ("public_tests", "private_tests", "generated_tests"):
            t = r[f] or {}
            tests += [{"input": i, "output": o} for i, o in zip(t.get("input") or [], t.get("output") or [])]
        if tests:
            yield key, r["prompt"], "code_stdio", {"tests": tests, "time_limit_s": r["time_limit"]}, \
                {"id": key, "contest_type": r["contest_type"], "n_tests": len(tests)}


def deepcoder():
    probs = {}
    for cfg in ("primeintellect", "taco"):
        for fi, rg, i, r in hfpq.column(REPO["deepcoder"], ["problem"], config=cfg):
            probs[f"{cfg}-{fi}-{rg}-{i}"] = (cfg, (fi, rg, i), r["problem"])
    cand = shuffled(probs, "deepcoder")[:45]
    tests = {}
    for cfg in ("primeintellect", "taco"):
        locs = [probs[c][1] for c in cand if probs[c][0] == cfg]
        for loc, r in hfpq.rows(REPO["deepcoder"], locs, ["tests"], config=cfg, threads=1, max_cell_bytes=MAX_TESTS_BYTES).items():
            if r:
                tests[f"{cfg}-{loc[0]}-{loc[1]}-{loc[2]}"] = jl(r["tests"])
    for key in cand:
        cfg, _, prob = probs[key]
        t = tests.get(key)
        if t is None:
            continue
        if cfg == "primeintellect":
            if not t or any(x.get("type") != "stdin_stdout" for x in t):
                continue
            tc = [{"input": x["input"], "output": x["output"]} for x in t]
        else:
            if t.get("fn_name"):
                continue
            tc = [{"input": i, "output": o} for i, o in zip(t["inputs"], t["outputs"])]
            tc = [x for x in tc if isinstance(x["input"], str) and isinstance(x["output"], str)]
        if not tc:
            continue
        prompt = prob if "standard input" in prob.lower() or "stdin" in prob.lower() else prob.rstrip() + STDIN_NOTE
        yield key, prompt, "code_stdio", {"tests": tc}, {"config": cfg, "n_tests": len(tc), "stdin_note_appended": prompt != prob}


def vcp(vrows):
    yield from vcp_pick(vrows, shuffled(vrows, "vcp"))


def kalomaze():
    rows = {r["problem_id"]: r for *_, r in hfpq.column(REPO["kalomaze"], ["problem_id", "prompt", "verification_info"])}
    for key in shuffled(rows, "kalomaze_unscramble"):
        r = rows[key]
        yield key, r["prompt"], "unscramble", {"ground_truth": jl(r["verification_info"])["ground_truth"]}, {"problem_id": key}


def if_multi():
    rows = {}
    for *_, r in hfpq.column(REPO["if_multi"], ["key", "messages", "ground_truth"]):  # prompts only, small
        rows.setdefault(r["key"], r)
    for key in shuffled(rows, "if_multi"):
        r = rows[key]
        yield key, r["messages"][0]["content"], "ifeval", {"ground_truth": r["ground_truth"]}, {"key": key}


def autoif():
    rows = {}
    def autoif_user(r):
        return {"conversation_id": r["conversation_id"], "user": r["messages"][0]["content"], "eval_funcs": r["eval_funcs"]}
    for *_, r in hfpq.column(REPO["autoif"], ["conversation_id", "messages", "eval_funcs"], reduce=autoif_user):
        u = r["user"]
        rows.setdefault(md5(u), (r["conversation_id"], u, r["eval_funcs"]))
    for key in shuffled(rows, "autoif"):
        cid, u, funcs = rows[key]
        uniq = list(dict.fromkeys(funcs))
        yield str(cid), u, "autoif", {"eval_funcs": uniq}, {"conversation_id": cid, "n_funcs": len(uniq)}


LETTER = re.compile(r"^\s*(?:\\text\{)?\s*([A-J])\s*\}?\s*$")


def osr2(sha):
    url = OSR2_URL.format(sha=sha)
    f = hfpq.pf(url)
    idx = []
    for rg in range(f.num_row_groups):
        for i, a in enumerate(f.read_row_group(rg, columns=["expected_answer"]).column(0).to_pylist()):
            if a and LETTER.match(a):
                idx.append((rg, i, LETTER.match(a).group(1)))
    log("osr2 single-letter rows", len(idx))
    cand = shuffled([f"{rg}-{i}" for rg, i, _ in idx], "osr2")[:150]
    letter = {f"{rg}-{i}": L for rg, i, L in idx}
    need = {}
    for c in cand:
        rg, i = map(int, c.split("-"))
        need.setdefault(rg, []).append(i)
    inputs = {}
    for rg, ii in need.items():
        col = f.read_row_group(rg, columns=["input"]).column(0)
        for i in ii:
            inputs[f"{rg}-{i}"] = col[i].as_py()
    for c in cand:
        yield c, inputs[c], "mcq_letter", {"letter": letter[c]}, {"row_group": int(c.split("-")[0]), "row": int(c.split("-")[1])}


def textbook():
    rows = {}
    for fi, rg, i, r in hfpq.column(REPO["textbook"], ["question", "subject", "reference_answer"]):
        if r["subject"] != "math" and (r["reference_answer"] or "").strip():
            rows[f"{fi}-{rg}-{i}"] = r
    for key in shuffled(rows, "textbook"):
        r = rows[key]
        yield key, OSR_PREFIX + r["question"], "ungraded", {"reference_answer": r["reference_answer"]}, {"subject": r["subject"]}


if __name__ == "__main__":
    revs = {k: revision(v) for k, v in REPO.items()}
    log("revisions", revs)
    ids = s1_ids()
    sft, base = s2_tables()
    vrows = vcp_rows()
    gens = {
        "s1_math": lambda: s1_math(ids), "s2_math": lambda: s2_math(sft, base), "openr1_math": openr1,
        "cf_cots": cf_cots, "deepcoder": deepcoder, "s1_code": lambda: s1_code(ids, vrows), "s1_cop": lambda: s1_cop(ids),
        "s2_code": lambda: s2_code(sft, base), "s2_cop": lambda: s2_cop(sft, base), "vcp": lambda: vcp(vrows),
        "s2_rg": lambda: s2_rg(sft, base), "s2_unscramble": lambda: s2_unscramble(sft, base), "kalomaze_unscramble": kalomaze,
        "if_multi": if_multi, "autoif": autoif, "osr2": lambda: osr2(revs["osr2"]), "textbook": textbook,
    }
    for domain, parts in QUOTA.items():
        for name, n in parts:
            take(domain, name, n, gens[name]())
    assert len(picked) == 1000 and len({p["uid"] for p in picked}) == 1000
    with open(P / "prompts.jsonl", "w") as f:
        for r in picked:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(P / "data" / "gold.jsonl", "w") as f:
        for r in gold:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (P / "data" / "dataset_revisions.json").write_text(json.dumps(revs, indent=1))
    log("wrote", len(picked))
