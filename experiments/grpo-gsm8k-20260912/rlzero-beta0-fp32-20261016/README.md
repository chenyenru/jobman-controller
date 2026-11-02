# RL-Zero GSM8K GRPO with KL off (beta=0) · Gemma 4 26B-A4B · 2026-10-16

User 2026-10-16: "Add another R1-Zero training for GSM8k with KL penalty turned off, accuracy based and format based reward turned on."
Choices (AskUserQuestion): capacity "Wait for us-east5"; priority "KL-off run first" (over the budget re-run); checkpoints "Every 5 steps";
budget hooks "Keep it".

- Experiment `gemma4-26b-a4b-gsm8k-grpo-rlzero-beta0-fp32-20261016` (board ACTIVE, `register.py`), job / W&B run
  `gemma4-grpo-rlzero-beta0-fp32-20261016-r1` (https://wandb.ai/yec01764/gsm8k-grpo-maxtext-tunix/runs/gemma4-grpo-rlzero-beta0-fp32-20261016-r1, created at first launch),
  unit `gemma-grpo-rlzero-beta0-fp32.service` (enabled), output `gs://rebecca_east5/afterpretraining/grpo-gsm8k/gemma4-grpo-rlzero-beta0-fp32-20261016-r1`.
- Recipe = RL-Zero (`stopturn4096-fp32-v5p64-20261001`) with `rl.grpo_beta=0.0` (entry + preflight assert it). Rewards unchanged and asserted:
  +1.0 exact answer, +0.1 exact <reasoning>/<answer> format, partial 0, penalties 0. Base 24548b62 (east5 copy), 233 updates
  (num_batches 234), batch 32 x 8, lr 5e-7, T 0.9 / top-k 50 / top-p 0.95, 4096 ctx, fp32 master weights, bf16 compute.
- Checkpoints every 5 steps, keep 2, regional bucket (no shared durable FS on these placements); up to ~29 min lost on v5p-64.
- Code: budget re-run template (RL-Zero entry + budget instrumentation, `reserved_elsewhere` guard) + topology-generic
  controller/entry/layouts from `sft160-rlvr-beta0-v5p32-20261003`: v5p-64 (micro 8) > v5p-32 (micro 4) > v6e-32 (micro 1, CP2), us-east5 only.
  Never takes a TPU assigned or reserved for another experiment; never provisions.
- Priority: `budget-rerun-fp32-v5p64-20261012/controller.py` gained `yields_to_priority()` (yields while this controller is live
  and has no placement); backup `controller.py.before-yield-20261016`; unit restarted, guard fingerprint = disk.
- Preflight: `pytest test_preflight.py test_layouts.py test_fp32_transfer.py` 17/17. Runtime not yet verified on TPU.
- 2026-10-16 ~19:45 UTC: PENDING_CAPACITY (no compatible READY rebecca TPU; east5-a v5p queued resources WAITING_FOR_RESOURCES,
  east5-b v6e-32s CREATING and reserved/assigned to Qwen3.5 DeepScaleR).
- Related: `rollout-comparison-20261009/analysis/rl0-format-investigation-20261016.md` (why RL-Zero s233's format breaks at T=1 / std prompt).
- User 2026-10-16 confirmed: "full 233 steps rlvr starting from the base model, with the same rlvr config" (same recipe as the SFT->RL beta=0 runs; all 7,473 GSM8K train rows; no reward change).
- 2026-10-17 05:41 / 05:52 UTC: two attempts on the new us-east5-b v6e-32s (runs 8b35233b, b70948db); both nodes hit maintenance and
  were preempted while initializing (no optimizer step). Pending since.
- 2026-10-18 (user: "have the tpus originally reserved for behavioral sampling also used for the kl-off rl-zero training"):
  `east5-v5p32-extra-20260915:0` (v5p-32) moved from the completed scoring run to this run (`reassign_20261018.py`; board backup
  `control-board.before-reassign-20261018.yaml`). The sampling run's eight v6e-8s and the v5p-16 can't hold the fp32 training state; not assigned.
- 2026-10-18 (user: "add a v6e-64 layout for the kl-off run"): `layouts.py` v6e-64 = FSDP16 x CP2 x TP2, micro 2 (accumulation 16;
  effective batch 32 x 8, fp32 master weights, recipe unchanged), rollout EP32 x TP2, 1024 KV blocks, offload on. This is the v6e-32 mapping
  scaled up: one sequence per FSDP shard per microstep as on the v6e-32. Weights and optimizer state per chip are half.
  Unvalidated: `capacity_policy.unvalidated_layouts=['v6e-64']`. A failure before its first optimizer step records
  `disabled_layouts` (not retried unchanged), and the first step records `validated_layouts`. Preference: v5p-64 > v5p-32 > v6e-32 > v6e-64,
  among READY + idle slices. Slot `us-east5-b-v6e64-one-20261012:0` moved from the completed Qwen3.5 SFT run
  (`reassign_v6e64_20261018.py`). Tests 17/17; controller restarted, code fingerprint c4b98e9b = disk. Backups `*.before-v6e64`.
- 2026-10-19 ~05:30 UTC (user: "in this case where the other run is stopped, v6e-32 should resume the first run because that first run
  has more progress"): slice priority between r1 and r2 (`../kloff_priority.py`, hooks in the identical `controller.py`; backup
  `controller.py.before-priority`). The run with more measured optimizer steps (tie: r1) leads. While the leader waits:
  - it may take a slice assigned or reserved to the other run, if its layouts support that TPU type; the assignment moves with the claim;
  - the other run does not launch on that TPU type;
  - if the other run is training on such a slice, it hands the slice over at a safe point: before its first new step, or right
    after a committed checkpoint (metadata read of actor/<step>). No completed step is lost.
  Other experiments' slices are unaffected. Both controllers restarted on the new code (fingerprints = disk); tests pass.
  At the change: r1 step 16 (checkpoint 15), r2 step 5 (checkpoint 5). r2's 05:05 v6e-32 was preempted by maintenance before restoring.
- 2026-10-20 00:51 UTC: fix. `regional_plan.resolve` rebuilds the worker plan from the last attempt's resolved plan, so its
  `capacity_policy` predated the v6e-64 addition. The worker's `layouts.py` therefore refused the 10-19 11:44 v6e-64 attempt with "Unsupported
  production placement", and the guard disabled v6e-64. That was a plan-propagation bug, not a layout failure. The controller now always
  carries the current `capacity_policy`/`layouts` into the resolved plan, and on startup it re-enables layout disables recorded before the
  fix with that error (`reenabled_layouts`). Backup `controller.py.before-planfix`. Both controllers restarted (fingerprints = disk);
  r1 kept training (step 49, v5p-64 borrowed from r2 at 22:32 under the priority rule). v6e-64 is still unvalidated.
- 2026-10-20 ~03:45 UTC: borrowing made symmetric (`kloff_priority.may_borrow`; backup `../kloff_priority.py.before-symmetric`). While one run
  is placed, the other may take any of its idle shared slices, so a borrowed slice no longer sits unused under the borrower's assignment.
  At the change the v5p-32, a v6e-32 and the v6e-64 were READY and idle while r2 waited. The leader still gets a slice back at the
  borrower's next committed checkpoint if it needs one. r2's allowed layouts now match r1's: v5p-64 > v5p-32 > v6e-32 > v6e-64, with v6e-64
  unvalidated (plan backup `plan.json.before-alllayouts`). Both controllers restarted (fingerprints = disk). r1 kept training (step 90,
  v5p-64); r2 launched on the v5p-32 from checkpoint 5.
- 2026-10-20 ~07:00 UTC (user: "Allow the 32-way split"). r2's 05:20 v6e-64 attempt failed at startup: the kernel contract
  (`gemma_production_kernel_contract.validate_effective`) allowed rollout EP 4/8/16 only, and the v6e-64 needs EP32. Changes, identical in
  r1 and r2 (backups `*.before-ep32`):
  - the contract allows EP32; the physical mesh check (attn_dp_expert = EP/4, expert 4, model 2) and all other checks are unchanged;
  - `layouts.kv_capacity_ok` derives attention groups from the chip count (EP/4: v6e-32 4, v6e-64 8). It used a fixed 4, which would
    have under-provisioned the v6e-64's KV cache;
  - v6e-64 `kv_blocks` 1024 -> 2048, the same per-chip cache as the v6e-32;
  - the controller lifts layout disables recorded before the change with 'Unvalidated requested inference mesh' (r2's v6e-64 re-enabled).
  EP32 rollouts are unvalidated: the run's existing rollout/actor log-prob consistency checks are the only validation, and v6e-64
  stays in `unvalidated_layouts`. Both controllers restarted (fingerprints = disk); r1 kept training (step 115, v5p-32).
