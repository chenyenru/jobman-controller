"""Write manifest.json: the resolved protocol for the 1,000-question DeepSeek V4.1 Flash domain run."""
import collections, hashlib, json
from pathlib import Path

P = Path(__file__).parent
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
prompts = [json.loads(l) for l in open(P / "prompts.jsonl")]
gold = {json.loads(l)["uid"]: json.loads(l)["grader"] for l in open(P / "data" / "gold.jsonl")}
counts = collections.Counter((p["domain"], p["dataset"]) for p in prompts)

api = {"base_url": "https://api.deepseek.com", "path": "/chat/completions", "key_env": "DEEPSEEK_API_KEY",
       # USD per 1M tokens, https://api-docs.deepseek.com/quick_start/pricing (read 2026-10-23)
       "pricing_usd_per_mtok": {"off_peak": {"input_cache_hit": 0.003, "input_cache_miss": 0.15, "output": 0.6},
                                "peak": {"input_cache_hit": 0.006, "input_cache_miss": 0.3, "output": 1.2}},
       "peak_hours_utc_weekdays": [[1, 4], [6, 10]]}
request = {"model": "deepseek-flash", "thinking": {"type": "enabled"}, "reasoning_effort": "max",
           "top_p": 0.95, "max_tokens": 393216, "stream": True, "stream_options": {"include_usage": True}}
manifest = {
    "experiment": "deepseek-v41-flash-domains-20261023",
    "version": 1,
    "purpose": "Teacher traces and pass rates: 200 questions per domain (math, code, logic, instruction following, science) "
               "from the candidate SFT/RL mixtures, 1 sample each from DeepSeek V4.1 Flash on the DeepSeek API.",
    "model": {"api_model": "deepseek-flash", "served_as": "DeepSeek-V4.1-Flash-1017 (pricing page, 2026-10-23)",
              "provider": "official DeepSeek API"},
    "api": api,
    "request": request,
    "messages": "single user turn = prompt; no system message; zero-shot",
    "samples_per_question": 1,
    "settings_rationale": "Same settings as deepseek-v41-flash-distill-20261007 (max reasoning effort, top_p 0.95; temperature is "
                          "ignored in thinking mode and the API has no seed), except max_tokens raised from 262,144 to the "
                          "current 384K output limit.",
    "schedule": "Off-peak only: no request starts during 01-04 or 06-10 UTC on weekdays or within 30 minutes before them.",
    "budget_usd": 20,
    "sampling": {
        "rule": "Per domain, 200 slots split evenly over the mixture's datasets that ship a gold answer or verifier; "
                "unique problems shuffled with random.Random('<dataset_key>-seed0'); first candidates passing filters and not "
                "duplicating an earlier pick in the same domain (normalized problem text) are taken.",
        "skipped": {"nvidia/Nemotron-SFT-ARC-AGI-v1": "no gold answers shipped"},
        "filters": {
            "openr1_math": "config default; question_type == math-word-problem (MCQ excluded); non-empty answer",
            "s1_code": "SYNTHETIC-1 verifiable_code problems that also appear in open-r1/verifiable-coding-problems-python_decontaminated "
                       "(9,307 of 39,590; same vfc_* ids); prompt and stdin/stdout tests taken from that copy, because the "
                       "PrimeIntellect parent's test column (row groups up to 832 MB) could not be streamed within the builder's memory cap",
            "code_tests_size": "problems whose stored test cell exceeds 20 MB are skipped",
            "deepcoder": "train configs primeintellect + taco only (lcbv5 functional/LiveCodeBench and codeforces test split excluded); stdin/stdout tests only",
            "s2_code": "stdin/stdout tests only",
            "vcp": "stdin/stdout tests only",
            "cf_cots": "config solutions_py_decontaminated; problem_type == diff (checker and interactive problems excluded); public+private+generated tests",
            "osr2": "expected_answer is a single letter A-J (MCQ); sampled from the original 1.6M-row parquet",
            "textbook": "subject != math; non-empty reference_answer",
            "autoif": "deduplicated by user prompt (first row kept); duplicate eval functions within a row removed",
        },
        "prompt_edits": {
            "openr1_math": "problem + '\\n\\nPlease reason step by step, and put your final answer within \\boxed{}.'",
            "s2_math": "same instruction appended when the stored prompt has no \\boxed instruction",
            "deepcoder/vcp": "a stdin/stdout + ```python instruction appended when the problem does not mention standard input",
            "textbook": "OSR-2's prefix 'Solve the following problem. Make sure to put the answer (and only answer) inside \\boxed{}.'",
            "others": "dataset prompt verbatim (SYNTHETIC-1/2 parent or SFT user turn, codeforces-cots prompt, IF user turn, OSR-2 input)",
        },
        "dataset_revisions": json.loads((P / "data" / "dataset_revisions.json").read_text()),
    },
    "counts": {f"{d}/{n}": c for (d, n), c in sorted(counts.items())},
    "graders": dict(sorted(collections.Counter(gold.values()).items())),
    "grading": "see grade.py docstring; only the final message content is graded; TextbookReasoning (100) is ungraded by choice",
    "grader_self_check": "each gold answer fed back as a response passes its grader for every gradable non-code item except "
                         "math-openr1_math-row013625, whose dataset answer is truncated mid-expression (kept, as sampled)",
    "prompts": {"file": "prompts.jsonl", "sha256": sha(P / "prompts.jsonl"), "n": len(prompts)},
    "gold": {"file": "data/gold.jsonl", "sha256": sha(P / "data" / "gold.jsonl")},
    "code_sha256": {f: sha(P / f) for f in ["build_prompts.py", "tools/hfpq.py", "run.py", "grade.py", "make_manifest.py"]},
    "ifevalg_open_instruct_commit": (P / "tools/open_instruct/IFEvalG/OPEN_INSTRUCT_COMMIT").read_text().strip(),
}
(P / "manifest.json").write_text(json.dumps(manifest, indent=2))
print(json.dumps({k: manifest[k] for k in ("counts", "graders", "prompts")}, indent=1))
