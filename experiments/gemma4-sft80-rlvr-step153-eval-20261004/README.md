# SFT80-RLVR step 153: GSM8K test and MATH-500 evaluation

Requested by the user on 2026-10-04: "stop the v5p-32 run, we already have the result. instead, run gsm8k held out and math500 evaluations. do this on v6e-8 in the same region too." The user then chose to start on the idle us-east5 v5p TPUs and also use us-east5 v6e-8 TPUs as they become READY.

- **Checkpoint:** `gs://rebecca_east5/afterpretraining/grpo-gsm8k/gemma4-sft80-rlvr-beta0-v5p64-20261004-r1/gemma4-sft80-rlvr-beta0-v5p64-20261004-r1/checkpoints/actor/153`, `model_params` only. The tree prefix is `base`, and the metadata sha256 is `610c3056…`. The checkpoint is fp32 and is evaluated in bf16. It is uploaded but not restore-verified.
- **Jobman experiment:** `gemma4-sft80-rlvr-step153-eval-20261004`. Controller unit: `gemma4-sft80-rlvr-step153-eval-20261004.service`.

| Key | Prompt | Comparable to |
|---|---|---|
| `gsm8k` | Standard: bare question, SFT chat template | SFT step 80: 1036/1319 (`gemma4-eval-minishards-20260919`) |
| `math500` | Standard: question + `\nPlease reason step by step, and put your final answer within \boxed{}.` | SFT step 80: 237/500 |
| `gsm8k_rl` | Labeled variant: RL training system prompt + blank line + question | fp32 GRPO step 233 RL prompt: 1160/1319 |
| `math500_rl` | Labeled variant: RL training system prompt; the last `<answer>` block is scored as `\boxed{}` | fp32 GRPO step 233 RL prompt: 269/500 |

Settings shared by all four keys:
- **Data:** GSM8K is `openai/gsm8k` main, test split, all 1,319 rows. MATH-500 is `HuggingFaceH4/MATH-500`, all 500 rows.
- **Decoding:** zero-shot and greedy, with 6,144 new tokens and 2,048 prefill. Stop tokens are [1, 106].
- **Evaluator:** MaxText `OfflineEngine` at rev `cc79eb8b` with the cache-fix attention, in bf16.
- **Scoring:** GSM8K uses numeric exact match. MATH-500 uses Math-Verify 0.9.0.

Each shard records its full protocol and protocol hash in `results/153/<key>/protocol.json`, and in W&B (`yec01764/gsm8k-grpo-maxtext-tunix`).

Placements:
- Rebecca TPUs in us-east5 only: v5p-64, v5p-32 and v5p-16 in us-east5-a, and v6e-8 in us-east5-b.
- Each TPU runs ep=4 × tp=2 per 8 devices, with FSDP over the remaining devices, `per_device_batch_size=1`, and 16-question minishards.
- A TPU is not used if an ACTIVE board experiment is assigned to it. A TPU is used only when all its hosts are idle.

## 2026-10-04 22:00 UTC: 32-question jobs on the v5p-64 (user request)

- **Problem:** the v5p-64 cleared fewer questions than the v5p-16 (112 against 256 in the first 2 h 20 min). Each 16-question shard filled only half of its 32 decode slots, and each decode step synchronizes 8 hosts.
- **Change:** the v5p-64 now takes two adjacent pending 16-question units as one job (`JOB_SIZE={'v5p-64':32}`). The result is stored under the first unit, and the second unit gets a `covered_by` stub so that no question is counted twice.
- **What stays the same:** prompts, decoding and scoring. Only the batch composition changes, and each shard's protocol records it (`batch`).
- **Change-over:** the v5p-64 worker that was running drains after its current shard. The controller then relaunches it with the new worker code. The v5p-32 and v5p-16 workers continue with 16-question jobs.

## 2026-10-04 22:04–22:18 UTC: all three v5p TPUs preempted

- Recorded at that point: 560 standard GSM8K questions, 442 correct. The two shards that were in progress return to the queue.
- The Jobman recovery service replaces the TPUs. The v5p-16 replacement is READY. The v5p-32 and v5p-64 replacements are PROVISIONING.
- **Fix:** the first launch attempt on the v5p-16 replacement failed with "Existing SSH trust for TPU worker 1 is missing". The controller now records host keys for all hosts of a new TPU once (`trust()`, the same as the training controller) before its idle check.

## 2026-10-04 23:00 UTC: v6e-16 and v6e-32 added (user request)

- The user asked to also use their us-east5 v6e resources. The controller now accepts v6e-16 and v6e-32 in us-east5-b.
- **v6e-16:** 4 hosts, FSDP 2, `per_device_batch_size` 0.5, decode batch 8. The KV cache per chip is the same as on the v6e-8.
- **v6e-32:** 8 hosts, FSDP 4, `per_device_batch_size` 0.5, decode batch 16. Batch 16 is the only setting that can work:
  - batch 32 OOMed at `init_decode_state` on 2026-09-23
  - batch 8 is not a multiple of FSDP × EP = 16
  - batch 16 is unvalidated, so a `RESOURCE_EXHAUSTED` failure disables v6e-32 for this eval (`state.json` → `disabled_accelerators`) and it is not retried unchanged.
- The board entry `compatible_accelerators` now includes v6e-16 and v6e-32.
- **22:53–22:57 UTC.** The user stopped `gemma-grpo-stopturn4096.service`, the old bf16 stop-turn run that the fp32 restart superseded.
  - `jobman-central-recovery` restarted it 35 s later, because the experiment lifecycle was still ACTIVE.
  - Its experiment `gemma4-26b-a4b-gsm8k-grpo-stopturn4096-20260922` is now PAUSED. The unit is stopped and disabled, and central recovery decides `preserve-inactive` for it (pass at 22:57:20 UTC).
  - Its 4 us-east5 v6e-32 board slots (`us-east5-v6e32-five-20260914:0/1/2`, `us-east5-b-v6e32-extra-20260915:0`) no longer block this eval.

## 2026-10-05 00:12–00:20 UTC: v6e-32 layout changed to ep=8, tp=4, FSDP 1 (user choice)

- **First layout:** ep4/tp2/FSDP4 with `per_device_batch_size` 0.5 (batch 16). Both v6e-32 attempts failed in `init_decode_state` with `RESOURCE_EXHAUSTED` ("Attempting to allocate 64.00M ... 2.33M free"). The OOM guard disabled v6e-32.
- **Cause:** the KV cache is sharded on tensor only, so 16 sequences × 8,192 context per 2-chip tensor group does not fit beside the weights on a 32 GB v6e chip. Batch 8 is not possible with FSDP4×EP4 = 16.
- **Change:** the worker now takes `ici_expert_parallelism` and `ici_tensor_parallelism` from the task, and each shard's protocol records them. The v6e-32 runs ep=8, tp=4, FSDP 1 with `per_device_batch_size` 0.25 (batch 8, a multiple of FSDP × EP = 8). The KV cache is split over 4 chips.
- **Risk:** this layout is unvalidated, because Gemma 4 has 2 KV heads, fewer than tp=4. Any failure of a v6e-32 worker now disables v6e-32 (`GUARD_ANY_FAILURE`), and it is not retried unchanged.
- The previous disable record is in `state.json` → `disabled_history`.

## 2026-10-05 00:45 UTC: RL-prompt keys moved to the front of the queue

- **Problem:** between 22:04 UTC and 00:42 UTC, nine us-east5 Spot TPUs (v5p-16/32/64 and v6e-32) were preempted, most within 15–20 minutes. A worker needs about 5 minutes to load, and a standard-prompt shard needs about 12 minutes or more because of answers that run to 6,144 tokens. So few shards finished.
- **Change:** the queue order is now `gsm8k_rl`, `math500_rl`, `gsm8k`, `math500`. RL-prompt answers are about 300 tokens, so their shards can finish within a short TPU life.
- **What stays the same:** each key's prompts, decoding and scoring. Standard GSM8K keeps its 608 completed questions and resumes after the RL-prompt keys.

## 2026-10-05 08:20 UTC: training gate closed by the reboot (fixed)

- **Cause:** the controller VM rebooted at 06:12 UTC, and the completed v5p-64 training unit, which was still enabled, started again. It overwrote its `controller-state.json` phase with `CONTROLLER_ERROR` ("external claim was completed or superseded"). This eval's gate required `TRAINING_COMPLETE`, so from about 06:13 UTC no worker was launched, including on an idle READY v5p-16 at 08:07 UTC.
- **Fix:**
  - The training unit is stopped and disabled, and its phase is restored to `TRAINING_COMPLETE` (backup: `controller-state.json.before-phase-restore`).
  - The gate now also accepts the Jobman lifecycle COMPLETED, together with a `completion.json` whose metadata sha256 matches `sources/153.json`.

## 2026-10-06: SFT160→RLVR step 73 added, RL-prompt priority (user request)

User goal: compare RL-zero (fp32 GRPO `actor/233`), SFT80→RLVR (step 153) and SFT160→RLVR (step 73) on GSM8K held-out and
MATH-500, **RL training prompt only** (user choice). RL-zero is already complete on both RL-prompt keys (1160/1319, 269/500).

- **New checkpoint:** `sources/73.json` → `gs://rebecca_east5/.../gemma4-sft160-rlvr-beta0-v5p32-20261003-r1/checkpoints/actor/73`,
  `model_params` only, tree prefix `base` (read 2026-10-06), metadata sha256 `7c13ec3f…` (training `completion.json`, step 73).
  Same region as step 153, so the same us-east5 TPUs and region-local reads; nothing is copied between regions.
- **Scope:** `STEPS=[153,73]`; step 73 runs only `gsm8k_rl` and `math500_rl` (`STEP_DATASETS`). Step 153 keeps all four keys.
- **Protocol:** unchanged apart from the checkpoint: same worker code, prompts, greedy decoding, 6,144 new tokens, 2,048 prefill,
  stops [1, 106], bf16, scorers. Each shard records its protocol hash in `results/73/<key>/protocol.json` and W&B
  (`gemma4-sft160-rlvr-step73-eval-*` runs; step-153 workers launched after this change are named `gemma4-sft80-rlvr-step153-eval-*` as before).
- **Priority:** tasks are ordered RL-prompt keys of every step first (gsm8k_rl 153/73, math500_rl 153/73), then the step-153 standard
  keys. An idle worker whose own step has only standard work left drains (`drain_reason=rl-prompt-priority`) while another step still
  has RL-prompt work, so its TPU is relaunched for that step.
- **Gate:** step 153 keeps its training gate; step 73 launches only if the SFT160 run's `completion.json` matches `sources/73.json`.
- Backups: `controller.py.before-sft160`, `test_preflight.py.before-sft160`. Preflight (6 tests) passes.

## 2026-10-16: all checkpoints (user: "all analyses should have all checkpoints")

- + step 73 (SFT160->RL) std keys `gsm8k`, `math500`; + RL-Zero step 233 std keys from the user-approved, crc32c-verified us-east5 copy
  (`sources/233.json`, explicit `load_parameters_path`; its RL-prompt eval exists from gemma4-grpo-stopturn4096-fp32-eval-rlprompt-20261003).
  The earlier RL-Zero std run (paused at 209/1,319, us-central1) is redone in full here; its 209 overlap is a reproducibility check.
- `step_committed(233)` = the copy's crc32c verification; checkpoint path uses `load_parameters_path` when present. Backups
  `*.before-allckpts`; preflight 7/7. Lifecycle COMPLETED -> ACTIVE. The us-east5 v5p slots are board-assigned to the tier-2 scoring
  run, so they are taken only after it completes (user: "after tier 2"); idle unassigned slots may be used earlier.

- 2026-10-16 14:50 UTC: the v5p-32 running step 73 std (worker ebf1c5b8, still loading the checkpoint, no rows yet) disappeared with
  every us-east5-a v5p slice; queued resources WAITING_FOR_RESOURCES. Controller active, relaunches when capacity returns.
