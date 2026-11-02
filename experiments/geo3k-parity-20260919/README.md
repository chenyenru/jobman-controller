# Qwen3-VL / VERL short Geo3K comparison

Experiment: `qwen3vl-2b-geo3k-verl-parity-20260919`.

Prepared initial seed 0: Qwen3-VL-2B-Instruct at a pinned revision, Geo3K train 2,101 rows, 20 rollout batches of 512 prompts and 5 completions, four 128-prompt optimizer updates per batch, 80 updates total. A fixed 10,240-index training schedule is shared with VERL. No automatic full-run or seed expansion.

The primary comparison is boxed-answer held-out accuracy on all 601 test examples at rollout batches 0, 5, 10, 15, 20, with greedy generation, 2,048 new tokens, zero shots, identical prompts, and separately reported format reward, truncation and extraction failures. Training reward and accuracy are logged through the existing trainer. Plot against cumulative training prompts; do not align VERL global steps with TPU optimizer updates without the four-to-one conversion.

`protocol.json` records model/data revisions, exact prompt settings, source/evaluator/template hashes, environment versions, data order, GRPO settings, and known framework differences. `input-audit.json` contains the inspected first prompt and answer. `config.yaml` is the eight-host TPU configuration. `run_verl.sh` is the GPU baseline entrypoint, pinned to `verl-reference` and its locked uv environment. Its Hydra overrides were validated. The VERL v0.9.1 release source is identical to the pinned commit `3efe38c` except `verl/version/version` (checked 2026-09-29), so the external GPU handoff uses the v0.9.1 release in place of `verl-reference`. A GPU run has not been launched; full GPU preprocessing/token and runtime parity still require validation there. The initial paired seed is exploratory; three paired seeds and a predeclared tolerance are needed for a stronger similarity claim.

The isolated source snapshot preserves the existing working-tree changes without changing the original repository. Focused tests check optimizer minibatch ordering, evaluation padding, and shared reward equivalence. They passed on the target worker's CPU runtime.

## Placement and current gate

Selected READY v6e-32: `rebecca-jobman-us-east5-v6e32-five-2026-r0f04703c57be77f1fb46` in `us-east5-b`; all eight workers' devices were verified idle before staging. Model, data and dependencies are prepared on every worker. The second tracked attempt is active. The first attempt exited before inference because JAX rank 0 mapped to physical worker 2; W&B authentication and checkpoint publication roles were corrected before retrying.

The user renewed the start instruction after the temporary same-slice NFS approval request. A temporary export restricted to the seven peer worker IPs is configured, with all clients mapped to the unprivileged experiment-directory owner. No persistent export file was added. The runtime launch is now in progress.

## Durability and continuation

Planned local shared NFS is staging, not durable storage. A full model/optimizer/counter archive is synchronously uploaded to the verified same-region `rebecca_east5` bucket after every rollout (4 optimizer updates). Public HF publication is planned every 20 optimizer updates and at final completion to `dureduck/qwen3vl-2b-geo3k-verl-parity-20260919`. Uploads retain all unverified versions and do not perform cleanup. The initial baseline outputs are durable; the first optimizer checkpoint is still pending. The 15-minute lost-progress target must be checked against measured rollout/save/upload latency; it is not yet verified.

`controller.py` records all worker statuses/log paths and their true optimizer-progress timestamps, publishes checkpoints, verifies final evaluation, and supports bounded same-placement recovery from transient transport failures once every worker is confirmed absent and the Jobman loss fence releases the claim. Deterministic runtime failures pause for diagnosis; the persistent counter caps failures without progress at three. No processes are killed. The controller is running as `geo3k-parity-20260919-controller.service`. Cross-placement recovery after TPU deletion is not implemented in this new adapter; it must remain pending and report the missing relocation capability rather than provision capacity or claim automatic replacement recovery.

Following storage approval: set up only a temporary restricted export, recheck idle devices, finish remote manifest synchronization, invoke `launch.py`, and start the controller as a tracked user service. Verify actual optimizer progress, initial outputs, online W&B URL, and first durable-save latency before reporting training as progressing.

## Initial baseline

146/601 correct (24.29%), 0-shot greedy evaluation with 2,048 new tokens. 376 truncations and 374 extraction failures; format accuracy 0%. Sampled outputs were inspected: boxed answers score correctly, and truncated examples often repeat reasoning without reaching an answer. The budget remains fixed for the comparison.

W&B: https://wandb.ai/yec01764/qwen3vl-verl-parity/runs/qwen3vl-2b-geo3k-verl-parity-20260919-tpu-seed0
