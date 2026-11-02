Focused review (read-only; do not modify files or run anything on a TPU or the network). Be terse; 10 minutes max.

User decision (2026-10-13): v3 restart with 256 answers per optimizer update (32 prompts x 8 generations), one update per
rollout (on-policy), dynamic sampling off, 48 updates (= one pass over the 1,532-question pool + 4 questions of pass 2);
LR 2e-6 / 10 warmup kept; held-out eval every 8 updates (7 evals, width 1024); checkpoints every 40 + final.
Staged change: /home/rebecca/geo3k-8b-v3-v5p64-20261011/analysis/batch256-20261013/ (stage.py, staged/, change.diff)
against the live experiment files (post merge-20261013, manifest ff6eb8c65afd). Files: config-train.yaml,
launch_worker_train.sh (CB pool 32 / min 16), train_entry.py (order prefix), supervisor.py (TOTAL=48), launch_train.py,
test_preflight.py, protocol-train.json/.sha256 (decision_record.batch_2026_10_13). Preflight on the staged files: 13 passed.
Real-code check on CPU: BatchingPlan(global_prompt_batch=32, train_micro_batch_local=4, logical_splits=1,
local_completions_per_logical_batch=32, completion_micro_batch_size=2, optimizer_updates_per_rollout=1), rollout_splits 1.

Check for defects that would break or silently change the run: data order/positions in train_entry.create_dataset with
LOCAL=4, UPDATE_LOCAL=4 (each update = contiguous 32-prompt slice; epochs field), runner epoch/step accounting with
max_steps 48, eval batches vs rollout steps, final checkpoint at 48 (runner saves at MAX_STEPS) and the supervisor's
completion check (TOTAL, final eval summary, checkpoint receipt), CB with one 32-row chunk (single-chunk dispatch,
admit 16, slots 32, min 16, vision caps scaling (65536*16/32)), LR warmup/schedule with 48 steps, guard_v3.py thresholds,
anything still assuming 240/60/384/96. Answer: defects (file:line, scenario), then GO / NO-GO for applying.
