"""Optional math-only sample: 100 problems from OpenR1-Math-220k `default` (local pinned parquet files, read-only).

  <venv with pyarrow>/python -I build_openr1_sample.py <dir with train-*.parquet> <out dir>

Eligible: non-empty answer, question_type != "proof", and at least one DeepSeek-R1 generation with
correctness_math_verify true (the same verifiable-answer requirement as the domain-mix math pool). Selection: the 100
eligible rows with the smallest sha256("0:nrp-teacher-trial:<uuid>"), so it does not depend on file order. Prompt:
problem + the DeepScaleR suffix used for the 200-prompt trial. Writes prompts.jsonl and sample-manifest.json.
"""
import hashlib, json, sys
from pathlib import Path

import pyarrow.parquet as pq

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
SUFFIX = " Let's think step by step and output the final answer within \\boxed{}."
REVISION = "e4e141ec9dea9f8326f4d347be56105859b2bd68"  # raw-files.json of the openr1-math-sft experiment
cols = ["problem", "answer", "problem_type", "question_type", "source", "uuid", "correctness_math_verify"]
key = lambda u: hashlib.sha256(f"0:nrp-teacher-trial:{u}".encode()).hexdigest()
rows, n_total = [], 0
files = sorted(raw.glob("train-*.parquet"))
for f in files:
    for r in pq.read_table(f, columns=cols).to_pylist():
        n_total += 1
        if (r["answer"] or "").strip() and r["question_type"] != "proof" and any(r["correctness_math_verify"] or []):
            rows.append(r)
rows.sort(key=lambda r: key(r["uuid"]))
pick = rows[:100]
out.mkdir(parents=True, exist_ok=True)
with open(out / "prompts.jsonl", "w") as fo:
    for r in pick:
        fo.write(json.dumps({"uid": f"openr1-{r['uuid']}", "dataset": "openr1-math", "prompt": r["problem"].strip() + SUFFIX,
                             "answer": r["answer"].strip(),
                             "meta": {k: r[k] for k in ("uuid", "source", "problem_type", "question_type")}},
                            ensure_ascii=False) + "\n")
(out / "sample-manifest.json").write_text(json.dumps({
    "repo": "open-r1/OpenR1-Math-220k", "config": "default", "revision": REVISION,
    "files": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
    "rows": n_total, "eligible": len(rows), "n": len(pick),
    "eligibility": "non-empty answer, question_type != proof, any(correctness_math_verify)",
    "selector": "smallest sha256('0:nrp-teacher-trial:<uuid>')", "prompt_suffix": SUFFIX,
    "prompts_sha256": hashlib.sha256((out / "prompts.jsonl").read_bytes()).hexdigest(),
    "grading_plan": "DeepScaleR RewardMathFn grader (grade_deepscaler in grade.py) against `answer`",
    "note": "Not decontaminated or deduplicated; the domain-mix grid pool (openr1-math-sft-20261022/data/build-L16384) is, once built."},
    indent=1))
print(len(pick), "of", len(rows), "eligible /", n_total)
