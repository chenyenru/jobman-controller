"""Write models/<model>/ for every model in models.json: manifest.json, and copies of prompts.jsonl and grade.py
(byte-identical, so each model directory has the same layout as the 2026-10-07 pilots and grade.py runs unchanged).

Context length: probes/<model>.json served_context when the probe found one, else the NRP catalog value, else 131072.
max_tokens and workers follow models.json fair_use.policy_for_this_trial.
A manifest is not rewritten once its model has saved responses unless --force is given (responses record the
manifest sha256 they were generated under).
"""
import hashlib, json, shutil, sys
from pathlib import Path

P = Path(__file__).parent
cfg = json.loads((P / "models.json").read_text())
FU = cfg["fair_use"]
force = "--force" in sys.argv
names = [a for a in sys.argv[1:] if not a.startswith("--")] or list(cfg["models"])
sha = lambda f: hashlib.sha256((P / f).read_bytes()).hexdigest()

for name in names:
    m = cfg["models"][name]
    d = P / "models" / name
    if (d / "responses").exists() and any((d / "responses").glob("*.json")) and not force:
        print(f"{name}: has responses, manifest kept (use --force)"); continue
    probe = {}
    if (P / "probes" / f"{name}.json").exists():
        probe = json.loads((P / "probes" / f"{name}.json").read_text())
    if probe.get("served_context"):
        ctx, ctx_src = probe["served_context"], "probe: backend validation error for an oversized max_tokens"
    elif m["catalog_context"]:
        ctx, ctx_src = m["catalog_context"], "NRP catalog (probe gave no context length)"
    else:
        ctx, ctx_src = 131072, "assumed 131072 (uncatalogued; probe gave no context length)"
    max_tokens = min(131072, (ctx // 3) // 1024 * 1024)
    policy = FU["concurrency_per_user_per_model"].get(name, FU["uncatalogued_default_concurrency"])
    workers = max(1, min(policy, int(0.35 * ctx) // (max_tokens + 1024)))
    request = {"model": name, **m["sampling"], "max_tokens": max_tokens, "seed": 0, **m["extra"],
               "stream": True, "stream_options": {"include_usage": True}}
    manifest = {
        "experiment": "nrp-llm-distill-20261022",
        "purpose": "Teacher trial: 1 reasoning trace per question from an NRP-hosted model on the same 200 prompts as the "
                   "gpt-oss-120b (OpenRouter) and DeepSeek V4.1 Flash (DeepSeek API) pilots of 2026-10-07",
        "model": {"nrp_id": name, "catalog_status": m["catalog_status"], "hf_id": m["hf_id"], "hf_revision": m["hf_revision"],
                  "hf_revision_note": "HF main at 2026-10-22; NRP does not publish the revision it serves",
                  "provider": "NRP managed LLM service (ellm.nrp-nautilus.io), free; served weights as named in the NRP catalog"},
        "api": {"base_url": cfg["endpoint"]["base_url"], "path": cfg["endpoint"]["path"], "key_env": cfg["endpoint"]["key_env"],
                "reasoning_fields": ["reasoning", "reasoning_content"], "retry_finish_reasons": ["error", "abort"]},
        "request": request,
        "thinking": m["thinking"],
        "sampling_source": m["sampling_source"],
        "serving_limits": {"context": ctx, "context_source": ctx_src, "policy_concurrency": policy, "workers": workers,
                           "rule": FU["policy_for_this_trial"], "rate_limit": FU["rate_limit"]},
        "messages": "single user turn = prompt; no system message; zero-shot",
        "samples_per_question": 1,
        "comparison_with_pilots": {
            "same_prompts_sha256": sha("prompts.jsonl"), "same_grader_sha256": sha("grade.py"),
            "pilots": ["/home/rebecca/gptoss-120b-distill-20261007", "/home/rebecca/deepseek-v41-flash-distill-20261007"],
            "differs": ["model and serving stack", "max_tokens bounded by NRP fair use (pilots: 117,964 and 262,144)",
                        "each model's own recommended sampling"]},
        "prompts": {"file": "prompts.jsonl", "sha256": sha("prompts.jsonl"), "n": 200,
                    "copied_from": "/home/rebecca/gptoss-120b-distill-20261007/prompts.jsonl (same build as the DeepSeek pilot)"},
        "grading": "grade.py from the pilots, unchanged: DeepScaleR RewardMathFn grader on the last \\boxed{} of the message "
                   "content; Sim2Reason numeric within 5% relative error. Reasoning text is not graded.",
        "caveats": ["Sim2Reason prompts include 33 synthetic_test and 2 IPhO validation rows: fine for comparing models, "
                    "but those traces must not be used for training."],
        "code_sha256": {f: sha(f) for f in ("run.py", "grade.py", "build_manifests.py", "probe.py", "models.json")},
    }
    d.mkdir(parents=True, exist_ok=True)
    (d / "responses").mkdir(exist_ok=True)
    for f in ("prompts.jsonl", "grade.py"):
        shutil.copyfile(P / f, d / f)
    (d / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(f"{name}: context={ctx} ({ctx_src}) max_tokens={max_tokens} workers={workers}")
