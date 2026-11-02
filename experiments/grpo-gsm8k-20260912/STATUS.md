# Gemma 4 26B-A4B GSM8K GRPO — status (updated 2026-10-01 20:10 UTC)

Source of truth for config: each experiment's `plan.json`. This file is the handoff summary.

## Current goal
Fresh GRPO run with **fp32 master weights** (bf16 compute), stop-turn fix, 4096 context, 233 steps,
on the user-designated on-demand **`us-central1-a/zhuangl-v5p-64`**, checkpoint every 25 steps.
Why fp32: bf16 weights could not absorb 5e-7 Adam steps (stopturn4096 bf16 reached step 115 in
central1 without learning; ~0.5% of weights changed).

## Directories
- `stopturn4096-fp32-v5p64-20261001/` — PRODUCTION. Controller `gemma-grpo-stopturn4096-fp32.service`
  (auto-recovery, Jobman record `gemma4-26b-a4b-gsm8k-grpo-stopturn4096-fp32-20261001`).
  State: `PENDING_CAPACITY`, **gated**: `plan.json capacity_policy.explicit_nodes_approved=false`
  (and the smoke's `smoke-state.json` must say `SMOKE_COMPLETE`). Flip the flag only on the user's go.
- `stopturn4096-fp32-smoke-c1-20261001/` — few-step smoke of the same recipe on zhuangl-v5p-64.
  `smoke_launch.py` (reuses production staging/launch code; no Jobman). `--observe-only` resumes,
  `--fetch-prepared` copies worker-0 prepared microbatches (ref logprobs) to `smoke-audit/prepared/`.
- `stopturn4096-fp32-diag-c1-20261001/` — forward-only reference-logprob diagnostic (done, see below).
- `stopturn4096-v5p64-20260922/` — old bf16 stopturn controller; **user should disable**
  (`systemctl --user disable --now gemma-grpo-stopturn4096.service`); it competes for the east5 v5p-64.

## Verified on hardware (smoke run f96081e4e232, 2026-10-01, offload=false)
- bf16 base checkpoint restores into fp32 params/moments/accumulator (`resolved-precision.json`: all float32)
- vLLM engine + KV cache bf16 with fp32 actor (`resolved-kernel-contract.json`)
- fp32->bf16 weight sync works; HBM peak 29.9 / 102.8 GB per chip; 6 steps, ~4.5-6.5 min/step
  (rollout dominates; train compute ~7 s/microbatch); step-5 full-state checkpoint saved.

## Problem found and ROOT-CAUSED (2026-10-02 01:40 UTC)
KL~10 at step 1 came from tunix `sft/sharding_utils.shard_input`: it calls
`jax.make_array_from_process_local_data(sharding, x)` WITHOUT `global_shape`, so each host's full
128-row rollout batch is treated as that host's local slice; rl_cluster then slices [0:128] of the
over-sized global array. On the v5p-64 FSDP16xTP2 mesh (even hosts hold batch shards 0-15, odd hosts
16-31) rows 64-127 of the scored batch are another host's rows 0-63 -> reference AND old logprobs of
completions 0-63 were stored against completions 64-127. Proof: ref logps of microbatch 1 are
byte-identical to microbatch 0 (and 3 == 2) in both smokes; in 96/96 "garbage" rows the breakdown
position == completion i's length (pad tokens). Nothing numerical was ever wrong; fp32 is fine.
(Codex review pointed at the missing global_shape; verified offline.) Earlier bf16 runs used layouts
where host shards were leading, which hid the bug.
Fix: `gemma_shard_input_fix.py` (smoke + production): host-replicated batches placed with
`jax.device_put(x, sharding)`; installed in the entry after the safe-transfer install; in the
production bundle + guard required list; plan.json protocol_change notes it.

## PRODUCTION COMPLETE (2026-10-03 03:48 UTC)
Run 5aeae43030ed on zhuangl-v5p-64 finished cleanly: 233 optimizer updates (tunix logs them 0-based, last
"Train step 232"), ~22 h, 0 failures. Final full-state checkpoint (verified metadata, committed):
gs://rebecca_central1/afterpretraining/grpo-gsm8k/gemma4-grpo-stopturn4096-fp32-v5p64-20261001-r1/gemma4-grpo-stopturn4096-fp32-v5p64-20261001-r1/checkpoints/actor/232
(also 225 retained). Controller phase TRAINING_COMPLETE, Jobman claim SUCCEEDED, W&B run finished.
Trajectory (10-step windows): acc 57.7% -> 75.9 (41-50) -> 84.5 (101-110) -> ~80-82% plateau to the end;
KL 2e-5 -> 2e-2; mean length 534 -> 309 (step 50) -> 465 (end). bf16 run was flat at 58%.
Controller completion check now uses FINAL_STEP=232 (tunix off-by-one).

## Next (not started)
- Held-out eval of checkpoint 232 (and 100) on GSM8K test / MATH-500 in central1 via the eval pipeline.
- Storage: checkpoints 225+232 ~620 GB (~$0.40/day); delete smoke/diag prefixes (~312 GB) in
  gs://rebecca_central1/afterpretraining/grpo-gsm8k/ (…-smoke-c1-…, …-diag-c1-…).
- User to disable old bf16 controller gemma-grpo-stopturn4096.service; fp32 controller unit can be stopped.
- Asia: queue asia-northeast1-b-v6e32-ten-20261002 (10 spot v6e-32 hold requests, some landing); no
  workload/region wiring exists for asia yet (no base checkpoint in rebecca_asia_northeast1).

## Commands (run on the controller VM)
```
# re-smoke / resume watch
cd /home/rebecca/grpo-gsm8k-20260912/stopturn4096-fp32-smoke-c1-20261001 && /home/rebecca/.venvs/jobman-v4/bin/python -u smoke_launch.py --observe-only
# fetch reference logprobs of microbatches 0-3 from worker 0
cd /home/rebecca/grpo-gsm8k-20260912/stopturn4096-fp32-smoke-c1-20261001 && /home/rebecca/.venvs/jobman-v4/bin/python -u smoke_launch.py --fetch-prepared
# production controller state
jq '{phase,optimizer_step,failures_without_progress,compatible_ready}' /home/rebecca/grpo-gsm8k-20260912/stopturn4096-fp32-v5p64-20261001/controller-state.json
```

## Constraints
Daily GCP spend < $10 (ban), target < $5; HF relay disabled; never copy checkpoints across regions;
TPUs free (TRC). ~/.claude/settings.json allows Bash for `smoke_launch.py` (smoke + diag dirs) and
`gcloud compute tpus tpu-vm ssh zhuangl-v5p-64 …`, so a new session can run/resume those itself;
other TPU SSH / unit stop-start is still the user's.

## 2026-10-04: fp32 run finished; zhuangl-v5p-64 returned to its owner
- **Training:** step 233 done. The final checkpoint is `gs://rebecca_central1/afterpretraining/grpo-gsm8k/gemma4-grpo-stopturn4096-fp32-v5p64-20261001-r1/gemma4-grpo-stopturn4096-fp32-v5p64-20261001-r1/checkpoints/actor/233`. Step 233 needed `num_batches=234`, because one GSM8K prompt over 256 tokens is filtered before slicing.
- **Evals:** all at step 233, using the RL training prompt, in labeled-variant directories. The standard-prompt GSM8K eval was paused at 209/1319.
  - GSM8K test: 1,160/1,319 = 87.9%. Directory: `../gemma4-grpo-stopturn4096-fp32-eval-rlprompt-20261003`.
  - MATH-500: 269/500 = 53.8%. Directory: `../gemma4-grpo-stopturn4096-fp32-math500-rlprompt-20261004`.
- **Node-only data archived:** the per-host rollout cache and audit files, deduplicated and zstd-compressed, 8.1 GB. Location: `gs://rebecca_central1/.../gemma4-grpo-stopturn4096-fp32-v5p64-20261001-r1/node-archive-20261004-zst/`. Manifest: `stopturn4096-fp32-v5p64-20261001/node-archive-20261004-zst.json`.
- **Release:**
  - The fp32 training controller and the three eval controllers are disabled.
  - `explicit_nodes_approved=false` is set in the plan.
  - The Jobman resource `rebecca-explicit-7d8a02f95418:0` is marked RELEASED (row kept for history), and the node is removed from the board assignment.
  - The worker-3 log-cleanup timer was removed.
  - All rebecca data was deleted on the 8 hosts (home except `.ssh` and default dotfiles, plus rebecca-owned temp files), including `~/.netrc`. The chips were verified idle.

## Storage cleanup 2026-10-05 (user-approved)
Deleted checkpoint folders only (run logs/metadata kept); per-folder log in storage-deletions-20261005.log:
- central1 fp32 smoke-c1 step 5 (271 GB)
- central1 bf16 stopturn4096-v5p64-20260922 steps 69 (partial), 113, 114, 115 (376 GB) - run superseded by fp32;
  it can no longer resume from GCS (eval of its step 35 uses the separate east5 eval-pins copy, untouched)
- east5 base-grpo-v5p64-east5-production-20260919 step 99 (117 GB)
Kept: fp32 232+233, sft80-v5p64 150+153, sft80-v6e32 105+110, sft160 50+73.
- Also deleted (user-approved, option C): east5 sft80-v5p64 step 150, sft80-v6e32 step 105, sft160 step 50 (825 GB).
  Remaining finals: 153, 110, 73 (none restore-verified; keep).

## 2026-10-12: compute-budget backfill + instrumented re-run (pending)
- Per-arm TPU chip-hours / FLOPs / tokens for every GSM8K SFT and RL run: `/home/rebecca/gsm8k-budget-metrics-20261012/BUDGET.md`.
- Instrumented re-run of the fp32 base-start run: `budget-rerun-fp32-v5p64-20261012/` (Jobman `gemma4-26b-a4b-gsm8k-grpo-fp32-budget-rerun-20261012`,
  unit `gemma-grpo-fp32-budget-rerun.service`), PENDING_CAPACITY. Launches only on an unreserved idle rebecca v5p-64; no HF publication.
- Note: the production controllers' `launch()` strips the target TPU from other experiments' `assigned_resource_ids`; the re-run copy
  refuses reserved capacity instead (`reserved_elsewhere`). `east5-v5p64-extra-20260915:0` is still reserved for the stale
  `gemma4-26b-a4b-gsm8k-grpo-base-start-20260912-r1` record.

## 2026-10-12 11:00 UTC — base-start paused (user)
User chose to pause `gemma4-26b-a4b-gsm8k-grpo-base-start-20260912-r1` and give its europe-west4 v6e-16 slot (`europe-west4-v6e16-extra-20260915:0`) to a separate Qwen3.5-4B GSM8K CoT SFT run (`qwen35-4b-base-gsm8k-cot6144-sft-euw4-20261012`).
- **Recovery unit:** `gemma-rlvr-v6e16-step2-resume-20260920.service` is stopped and disabled.
- **Claim:** `cd9a586e96fe` is closed (LOST).
- **Lifecycle:** PAUSED.
- **Controller state:** `controller-state.json` phase is PAUSED_BY_USER.

The attempt was at optimizer step 0 when the spot slice was PREEMPTED (~10:55). The resume point is still step 2.

To resume, set the lifecycle to ACTIVE, put the slot back in this run's `assigned_resource_ids`, and enable and start the unit.
