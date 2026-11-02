Second-pass, read-only review of fixes applied after your first review (codex-review.md in this directory). Working directory: /home/rebecca/geo3k-8b-v5p64-20261009. Do not modify files, do not run training, network, GCS, TPU or ssh commands, and do not open credential/token files (~/.netrc, ~/.codex/auth.json, *.auth*, claim*.json, .auth/).

Fixes claimed (verify each actually resolves the issue and introduces no new bug):
1. config-train.yaml vision caps raised for rollout batch 16: forced_length 16384, forced_windows 17, forced_hw 16384.
2. train_entry.py evaluate(): results namespaced under evaluation/train-<manifest_sha256[:16]>/update-<step>/; existing rank files verified (manifest hash + optimizer step) before reuse; aggregation verifies rows.
3. W&B: held-out metrics logged with step=optimizer_step+1, commit=False, plus define_metric axis heldout/optimizer_step; resumed attempts get a separate W&B run id (launch_worker_train.sh).
4. source/qwen3vl/grpo/runner.py now calls the evaluator at the restored boundary on every start (see source-changes.patch); evaluate() skips if the summary exists (decision broadcast from rank 0). train_worker.py takes the starting step from RESTORED_CHECKPOINT_STEP so a resume at 240 can finish SUCCEEDED.
5. launch_train.py: all fallible preflight before ExternalRuns.claim; claim observed ABSENT if wrapper launch fails.
6. All ranks print DURABLE_CHECKPOINT_STEP after coordinated verification; wrapper parses it.
7. Coordinated failure: _all_ok() uses process_allgather of local error flags around save and eval; commit-timestamp guard (commit must not predate the save by >300 s).
8. protocol-train.json stale fields fixed.

Also re-check for regressions: multi-host collective ordering (every rank must call the same collectives in the same order on every path, including the early-return 'already done' path and exception paths), wandb.log semantics with explicit step and commit=False when the runner then logs step k+1 with commit=True, and whether process_allgather/broadcast_one_to_all are safe to call at these points in the runner loop. Reference files: train_entry.py, train_worker.py, launch_worker_train.sh, launch_train.py, config-train.yaml, protocol-train.json, source-changes.patch, source/qwen3vl/grpo/{runner.py,tracking.py,runtime.py}, source/qwen3vl/rollout/qwen3vl_vanilla_rollout.py.

Output: per fix, resolved / not resolved (with file:line and reason). Then any new findings ranked blocker/major/minor with concrete failure scenario and suggested fix. Separate confirmed from suspected. Be concise.
