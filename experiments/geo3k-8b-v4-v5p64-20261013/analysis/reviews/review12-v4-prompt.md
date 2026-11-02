Review (read-only; do not modify files or run anything on a TPU/remote host/network). Be terse.
New experiment v4 = clone of v3 for a fresh run from step 0 with 768 answers per optimizer update (96 prompts x 8; 12 per
host), 1 update per rollout, dynamic sampling off, 64 updates (4 passes), same data order as v3, all other settings as v3.
Dir /home/rebecca/geo3k-8b-v4-v5p64-20261013 (clone_v4_experiment.py, stage_workers.py); diffs vs v3:
analysis/v4-vs-v3.diff (scripts/config/preflight/guard) and analysis/v4-vs-v3-protocol.txt (manifest). Preflight in the v4 dir:
14 passed. Real-code CPU check: BatchingPlan(global_prompt_batch=96, train_micro_batch_local=12, logical_splits=1,
local_completions_per_logical_batch=96, optimizer_updates_per_rollout=1), rollout_splits 3. Workers staged + tree sha verified.
Control board: v3 assignment moved to v4 (rebecca-explicit-7d8a02f95418:0). v3 is PAUSED in Jobman, supervisor stopped+disabled.
Launch plan: register Jobman experiment ACTIVE + shard train-seed0 (register_experiment_shards), create systemd unit
geo3k-8b-v4-v5p64-20261013-supervisor.service (copy of v3's with v4 paths), START_AUTHORIZED, start unit, confirm code_sha +
phase, start guard_v4 (GUARD_EXTRACTION_MAX=197).
Check: (1) anything still pointing at v3 (paths, experiment id, bucket prefix, W&B ids, EVAL_ROOT) that would write into v3's
checkpoints/evals or read v3 state; (2) the 96-prompt geometry end to end (train_entry data positions with LOCAL=12,
UPDATE_LOCAL=12, CB with 3 chunks of 32 rows: admission vision caps, slots 96/min 16, compaction 96->48->24), eval/save
schedules, completion at 64; (3) supervisor/launcher assumptions for a brand-new experiment (no checkpoints, no runs, shard
registration, lifecycle); (4) the guard for v4. Answer: defects (file:line, scenario), then GO / NO-GO.
