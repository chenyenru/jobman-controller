You are reviewing code for a Qwen3-VL-8B GRPO training run on a TPU v5p-64 (8 hosts x 4 chips, JAX multi-host, us-central1). Training has NOT been launched; this is a pre-launch correctness review. Read-only: do not modify files, do not run training, do not run network/GCS/TPU/ssh commands. Do NOT open credential or token files (~/.netrc, ~/.codex/auth.json, any *.auth*, claim*.json, .auth/ dirs).

Working directory: /home/rebecca/geo3k-8b-v5p64-20261009

New/changed files to review (primary focus):
- train_entry.py — experiment entry wrapping qwen3vl.grpo.runner.main: fixed 60-rollout-batch data order (train-order-240.json), sampling-manifest override, W&B extra config, a checkpoint save hook that verifies Orbax commit in GCS and writes receipts, and a held-out eval (replaces parity_eval.evaluate) that exchanges per-rank results through a GCS bucket instead of a shared filesystem.
- train_worker.py — per-host wrapper: launches train_entry.py, tails the log, writes an atomic status JSON (phase, optimizer step, durable step, W&B URL).
- launch_worker_train.sh — per-host bash launcher (idle check, libtpu lock, env, optional resume step -> --set checkpoint.resume_from/resume_step).
- launch_train.py — controller-side launcher (Jobman claim, W&B key to one worker, parallel ssh launch). control.py has its helpers.
- config-train.yaml (+ protocol-train.json for intended settings): 240 optimizer steps, 60 rollout batches x 512 prompts x 5 generations, 128-prompt optimizer minibatches, completion micro-batch 1, rollout batch_size 16, max_new_tokens 4096, cache 5120, buckets [3072,5120], DAPO overlong buffer 1024 penalty 1.0, checkpoints every 80 steps to gs://rebecca_central1/.../checkpoints, max_to_keep 2.
- gcs-checkpoint-paths.patch — patch to source/qwen3vl/grpo/tracking.py and source/qwen3vl/grpo/runner.py so gs:// checkpoint paths are not collapsed by pathlib.Path (now etils.epath).
- storage_test.py (already run successfully; lower priority).

Reference (the proven 2B run these were adapted from): /home/rebecca/geo3k-parity-20260919/{entry.py,worker.py,launch_worker.sh,launch.py} and its source/qwen3vl/grpo/parity_eval.py. The trainer is source/qwen3vl/grpo/{runner.py,config.py,data.py,runtime.py,tracking.py,training.py}.

Look for real bugs that would crash, hang/deadlock multi-host, corrupt or silently change training semantics, lose checkpoints, or break resume. In particular check:
1. Data order indexing in train_entry.create_dataset: does each host get the right 64 prompts per rollout batch so that the runner's 128-prompt optimizer minibatches are contiguous slices of train-order-240.json, consistent with how runner.py consumes/gathers prompts across 8 processes? Any interaction with rollout batch_size 16 or resume (prompts_to_skip)?
2. The sampling-manifest override vs runner's Geo3K epoch check and any other use of those fields.
3. save_verified hook: multi-host collectives (sync_global_devices, broadcast_one_to_all) — any path where hosts diverge and deadlock; is manager.directory usable with epath for gs://; is the forced save at max_steps handled; Orbax max_to_keep deletion timing.
4. The eval: barriers, GCS create-once uploads on re-run after resume, rank-0 aggregation, wandb step usage vs runner's own wandb.log steps (monotonic step conflicts?), shapes (19 chunks x 4) vs rollout batch_size 16, max_new_tokens assertion.
5. Remaining gs:// path breakage anywhere else the checkpoint/resume directory is used (runner.py, tracking.py, config.py, sample dumps).
6. Resume path end to end (launch_worker_train.sh --set flags, config validation of resume_from/resume_step, restore_full_state, data skipping).
7. Wrapper regexes vs actual runner log formats; status correctness; bash pitfalls (set -u with empty arrays, quoting).
8. Anything in the config that contradicts protocol-train.json.

Output: a ranked list of findings. For each: severity (blocker/major/minor), file:line, what goes wrong and the concrete scenario, and a suggested fix. Separate confirmed issues (you traced the code) from suspicions. If something is fine, say so briefly for each of the 8 checks. Be concise.
