# Optimization handoff 2: Qwen3-VL-8B Geo3K GRPO v3 on zhuangl-v5p-64 (2026-10-12 ~21:00 UTC)

Supersedes analysis/OPTIMIZATION-HANDOFF.md (read it too for machines/pitfalls). The agreed goal, correctness gate,
stop rule and decision log are in analysis/GOAL.md (also committed as experiments/geo3k-v3/GOAL.md on the branch).

## Standing instructions (user)
- v3 stays PAUSED (`/home/rebecca/geo3k-8b-v3-v5p64-20261011/PAUSE`). Restart only on the user's explicit go. The user
  wants MORE optimization before restarting.
- Correctness first, then optimization. Stop rule: stop when the next idea is worth < ~5%, applied per phase
  (generation = rollout on the slowest host; training = the 4 optimizer updates per rollout step).
- Ask BOTH Fable (Agent tool, model "fable", read-only) and Codex (read-only:
  `codex exec --skip-git-repo-check --sandbox read-only -c model_reasoning_effort=xhigh "..." < /dev/null`, detached with
  setsid nohup, log under analysis/reviews/) to review: code changes, correctness evidence, and any merge.
- Never: Hugging Face publishing, cross-region GCS copies, reading credential files, re-arming the deadline stop.
- User decisions recorded: per-row sampling seeds with grouped decode (approved); C1 = relative to the mb1 + f32-logits
  baseline (pooled <= 1.2x, each row <= 1.5x); restart preparation before the remaining correctness benches.

## Current state (everything merged, staged, verified; NOT launched)
- Code: branch `geo3k-v3-opt-20261012` of chenyenru/qwen3vl-tpu (private), worktree
  `/home/rebecca/repo/qwen3vl-tpu-geo3k-v3-opt`, head `b60c3cc` (= `a1576a9` code + experiments/geo3k-v3/ config copies).
  Commits: 9508094 v3 source snapshot; fc72292 changes; 6bd23eb review fixes + remat modes; a1576a9 lagged NaN probe;
  b60c3cc experiment config copies.
- Experiment dir `source/qwen3vl` + `source/tests` == branch tree (byte-identical). Dev tree `dev-opt3/source` == same.
  For new work, copy dev-opt3 to dev-opt4 (dev-opt3 now equals production).
- Live launcher flags: QWEN3VL_GC=update GRAD_SHARDING=param DECODE_GROUP=2 ACTOR_VISION_MIN_PATCHES=1024 LOGITS_F32=1
  DEBUG_NONFINITE=0 (+ VISION_WINDOW_MAX=1024 SORT_MICRO_BY_LENGTH=1 KV_WRITE=shared_cond CAUSAL_MASK=index);
  config-train.yaml completion_micro_batch_size: 2. Manifest protocol-train.json sha 9b2d458caf58; test_preflight.py 13/13;
  23 changed files hash-verified on all 8 workers. Pre-merge originals: analysis/pre-merge-20261012/; diff:
  analysis/merge-20261012/merge.diff. No v3 checkpoints exist (fresh start from step 0).
- ANY further change to production must repeat: merge into source/, update protocol-train.json (file_sha256,
  config_sha256, source_patches/performance/decision_record), regenerate protocol-train.sha256, run test_preflight.py
  from the experiment dir, restage, sha256-verify every changed file on all 8 workers, Fable+Codex merge review, and
  update experiments/geo3k-v3/ on the branch.

## Measured performance (analysis/integ-timing/RESULTS.md, attempt7-full-candidate)
| | start of 2026-10-12 | now |
|---|---|---|
| warm optimizer update | ~119 s | ~49.6 s (47.9-52.1) |
| training phase / rollout step | ~475 s | ~200 s |
| rollout (slowest host) | ~390 s | 241-313 s across hosts |
| rollout step total | ~860 s | ~530 s |
| compile updates per process start | 2 (~1200 s) | 1 (~666 s) |
Peak HBM 79.8 / 95.7 GiB (less headroom than before). Importance ratios mean ~1.0000, per-update min 0.026-0.24, max 2-7.

Where the gains came from: GC control (Python gen-2 GC stalls; analysis/micro-timing-gc), reduce-scatter weight grads
(mb2-bench), mb2 with per-row vision padding + f32 logits (fixes a bf16 LM-head rounding defect at mb2;
analysis/mb2-check), no per-micro NaN-probe sync (nonfinite-off, -10% training), grouped decode of chunk pairs
(decode-batch, group-check2), one vision bucket (fewer compiles).

## Correctness gate status (analysis/GOAL.md, analysis/reviews/review*-*.{md,log})
- Pass: C1 (relative rule), C5 (HF fp32 == ours; HF bf16 shows the same repeated-text outliers), C6 (all failures
  pre-existing, cpu-suite/RESULTS.md), C7 merge-vs-permutation evidence.
- Not formally closed (benches written, NOT run): analysis/correctness3/bench_correctness3.py (exact ratio-1 grads via
  old_per_token_logps=None, fp32-mb2 and bf16-repeat controls, per-layer error breakdown, row-isolated buckets incl. 2048)
  and analysis/c4/bench_c4.py (today vs candidate sampler-vs-trainer per-token spread + worst tokens). Lagged NaN probe
  (QWEN3VL_DEBUG_NONFINITE=lagged) is CPU-tested only; harness analysis/nonfinite-lagged/ ready.
- Pre-existing finding (non-blocking): bf16 gradient cosine 0.69 (mb1) / 0.87 (mb2) vs fp32 on one 16-row batch
  (correctness2). Fable suggested ~10 TPU-min controls before restart (in correctness3).

## Remaining optimization ideas (estimates; measure before claiming)
Generation (~300 s, slowest host gates):
- Decode cost model: ~4.7 ms fixed + ~0.13 ms per live row per step (decode-batch/RESULTS.md).
- Group 3 chunks instead of 2: simulated 240 -> 228 s (~5%), needs a third KV cache (~12 GB/chip) - HBM peak is 79.8 GiB.
- Rollout batch 128: prefill OOMs (needs 67 GB reservation; vision 131072 patches) -> would need chunked prefill;
  decode cost per row ~-17% at B128 (estimate).
- Shrinking the merged batch when few rows remain (B32/B16 programs: 9.0/7.2 ms vs 13.2 ms per step).
- Load balance across hosts (slowest host 313 s vs fastest 241 s).
Training (~200 s):
- Remat `dots`: -2.8% at mb2 (below 5%; code exists, QWEN3VL_REMAT). Finer sequence buckets: ~3% (est.).
- Micro-batch 4 (memory risk at 5120), mesh layout (tp all-reduces ~8% of device time; unmeasured).
- Compile time (~666 s once per process start; JAX 0.9.2 persistent cache writes only from process 0).

## Harnesses (all under analysis/, each has run.py + launch.sh; run.py stages files with sha256 checks)
- integ-timing/ (real trainer, flags in extra.env; analyze_timing.py), micro-timing-gc/, nonfinite-off/, nonfinite-lagged/
- decode-batch/ (decode ms/step vs batch), group-check2/ (grouped decode equivalence), mb2-bench/, remat-bench/
- correctness2/ (+ hf_check.py on worker 7), correctness3/ and c4/ (not run), cpu-suite/ (CPU suite procedure)

## Pitfalls learned today
- Chaining TPU jobs with systemd units: each run.py waits for the PREVIOUS unit; never make two units wait on each
  other (deadlock). run.py is read when the unit starts: editing it later has no effect - restart the unit.
- Never edit a file that a starting run.py is staging (hash check fails, by design).
- JAX rank != worker index (rank 0 = worker 1): fetch per-rank files with a wildcard.
- Unquoted bash heredocs expand $VARS (broke a pytest command once); use <<'EOF'.
- Exclude .git when tarring dev trees (the 280 MB .git cost ~2.5 GB of egress once).
- The controller VM has no numpy in the default python: use /home/rebecca/.venvs/qwen3vl-eval/bin/python.
- CPU tests: run on worker 7 CPU (JAX_PLATFORMS=cpu) in /home/rebecca/cpu-tests/<dir>; HF reference venv at
  /home/rebecca/mask-test/hfref-venv on worker 7. paged_decode tests take > 2 h on CPU (interpret mode).
- Grouped decode merge must stay per-array (whole-tree gather OOMs: cache is batch-sharded over the 4 local chips).
- GC off during updates leaks device buffers held by cycles unless gc.collect() runs after the updates (fixed).
