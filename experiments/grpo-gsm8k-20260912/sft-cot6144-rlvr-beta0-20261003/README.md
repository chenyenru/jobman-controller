# GSM8K RLVR from SFT steps 80 and 160 (beta 0, SFT-unseen rows only)

Requested by the user on 2026-10-03. Run RLVR on the Gemma 4 26B-A4B synthetic-CoT6144 SFT checkpoints at steps 80 and 160.
Step 233 is skipped because it saw every GSM8K train row. Each run trains only on the GSM8K train rows its checkpoint did not see in SFT.
The recipe is the grpo-gsm8k fp32 stop-turn setup (`../stopturn4096-fp32-v5p64-20261001`) with KL beta = 0.

| | SFT-80 | SFT-160 |
|---|---|---|
| Run directory | `../sft80-rlvr-beta0-v6e32-20261003` | `../sft160-rlvr-beta0-v5p32-20261003` |
| Jobman experiment | `gemma4-26b-a4b-gsm8k-sft80-rlvr-beta0-20261003` | `gemma4-26b-a4b-gsm8k-sft160-rlvr-beta0-20261003` |
| Controller unit | `gemma-grpo-sft80-rlvr-beta0.service` | `gemma-grpo-sft160-rlvr-beta0.service` |
| TPU (user-selected, exact) | `rebecca-jobman-us-east5-v6e32-five-2026-rd9277da18589a5f8c395` (v6e-32, us-east5-b) | `rebecca-jobman-east5-v5p32-extra-202609-rbfa2d1c1bf2988adadbc` (v5p-32, us-east5-a) |
| Init checkpoint | HF `checkpoint-80` @ `0176ec98…` | HF `checkpoint-160` @ `72b412f3…` |
| Unseen rows / steps | 4,915 / 153 (19 dropped by drop_remainder) | 2,357 / 73 (21 dropped) |
| W&B (project `gsm8k-grpo-maxtext-tunix`) | run `gemma4-sft80-rlvr-beta0-v6e32-20261003-r1` | run `gemma4-sft160-rlvr-beta0-v5p32-20261003-r1` |

SFT-80 was first planned for the east5 v5p-64. That TPU's queued resource became SUSPENDED after the VM reboot on 2026-10-03, so the user moved this run to the v6e-32.

## Data selection

- **Script.** `reconstruct_sft_order.py`. Outputs are in `data/`: `consumed_order.json`, `unseen_step{80,160}.parquet` and `summary.json` (counts, sha256 and method).
- **How the order was reproduced.** The SFT run trained on the v6e-16 with 4 processes in every placement (see `same-topology-validation.json`), using datasets 5.0.1 and MaxText cc79eb8.
  - It first shuffled the whole stream once: `IterableDataset.shuffle(seed=42, buffer_size=7456)`.
  - `HFDataSource` then gave host r every 4th row (`split_dataset_by_node(world_size=4)`).
  - Each host took 4 rows per microbatch, with 2 microbatches per optimizer step.
  - So the rows seen by step k are exactly the first 32·k rows of the shuffled stream. This is asserted in the script.
  - Restores replay the iterator (`resume_guard.install_data_resume`), so restarts did not change the order.
- **What the check covers.** The order is reproduced by running the same code path with the pinned package versions. No per-batch training evidence was recorded to compare it against.
- **Mapping to GSM8K.** Rows are mapped to `openai/gsm8k` train by whitespace-normalized question text.
  - 7 SFT rows are not GSM8K problems (AMC/AIME-style). They have no GSM8K counterpart and are ignored.
  - 25 GSM8K train rows were never in the SFT data. They are unseen by every checkpoint, so both runs include them.
- **Format.** Each run's parquet keeps the original `question` and `answer` columns and is passed as `hf_train_files`. MaxText then applies the same openai/gsm8k processing, prompt template and reward, followed by grain `shuffle(seed=42)`.

## Checkpoint staging

The checkpoints come from the public HF revisions. Every file was checked by sha256 against `publication-manifest.json`. Staging ran on an east5 TPU host and wrote to
`gs://rebecca_east5/afterpretraining/grpo-gsm8k/sft-cot6144-inputs/<revision>/checkpoints/<step>/{model_params,_CHECKPOINT_METADATA,stage-receipt.json}`.
Script: `stage_sft_checkpoint.py`. Nothing was copied directly between regions.

## Changes from the source recipe

These are listed in each `plan.json` under `protocol_change`:
- Init from the SFT `model_params` with a fresh optimizer.
- `rl.grpo_beta=0.0`.
- `hf_train_files` set to the unseen-rows parquet.
- `num_batches` and `learning_rate_schedule_steps` set to one pass over the unseen rows.
- Layouts:
  - v5p-32: FSDP8×TP2, micro 8.
  - v6e-32: the bf16 stop-turn v6e-32 mapping (micro 1, FSDP8×CP2×TP2, 4 seqs, 1024×128-token KV blocks).
  - Both keep batch 32×8 and fp32 master weights. Neither has been checked for memory fit.

## Checkpoints and publication

- **Cadence.** As in the source setup: a full-state checkpoint every 25 optimizer steps, keeping 2, written to `rebecca_east5` (`<output_uri>/<job_id>/checkpoints/actor/`).
- **Hugging Face.** Publication is off, as in the source plan. The HF token on the controller expired on 2026-10-03, so publishing would need `hf auth login` first.

## Code

- `patch_code.py`: adapts the copied fp32 adapter. It reads worker count and total steps from the plan, adds the beta=0 and data checks to the entry's `validate_config`, and restricts the controller to the selected TPU.
- `build_plan.py`: writes each `plan.json`.
- `register.py`: adds the board entry.
- `test_preflight.py` and `test_layouts.py`: run in each run directory.

## Log

- **2026-10-03 05:39.** Both controllers started.
- **SFT-160 first attempt (`bb651bb58c3d`).** It loaded the checkpoint and generated and scored the step-1 rollouts. It then ran out of memory loading `jit_accumulate` (needed 69.32G, 66.27G free). The v5p-32 microbatch went from 8 to 4, so accumulation went from 4 to 8 with the effective batch unchanged (`layouts.py`).
- **SFT-160 second attempt (`43a61da48cc7`).** It was launched by the pre-restart controller with microbatch 8, so it was rejected by `validate_config` and is not a training failure. The next attempt, `bcb50f1f3c59`, used microbatch 4.
- **First measured steps.**
  - SFT-80 (v6e-32): step 1 at 07:06 UTC, about 13–14 min/step, mostly rollout. Initial check_numbers reward is about 0.80; KL is logged as 0 (beta 0).
  - SFT-160 (v5p-32): step 1 at 08:20 UTC.
- **W&B, verified running.**
  - https://wandb.ai/yec01764/gsm8k-grpo-maxtext-tunix/runs/gemma4-sft80-rlvr-beta0-v6e32-20261003-r1
  - https://wandb.ai/yec01764/gsm8k-grpo-maxtext-tunix/runs/gemma4-sft160-rlvr-beta0-v5p32-20261003-r1
- **About 08:44.** The SFT-80 v6e-32 was reclaimed after step 6, before any checkpoint. The controller now follows Jobman replacements of the `us-east5-v6e32-five` request.
- **About 15:33.** SFT-160 completed: step 73 of 73, final checkpoint `gs://rebecca_east5/afterpretraining/grpo-gsm8k/gemma4-sft160-rlvr-beta0-v5p32-20261003-r1/gemma4-sft160-rlvr-beta0-v5p32-20261003-r1/checkpoints/actor/73`. It is not yet restore-verified.
- **19:10–19:15.** SFT-80 may also run on the v5p-32 layout (micro 4, as SFT-160 used), including replacements of the `east5-v5p32-extra` request. The v5p-32 itself was then reclaimed as well. No rebecca us-east5 TPU exists at 19:15, so SFT-80 is pending capacity, still at 6 steps lost.
- **2026-10-03 23:18 – 2026-10-04 00:29.** SFT-80 had 7 back-to-back attempts on the replacement v5p-32 (`…re22463a30bb9ea18ffff`). Every one died at worker start with `Unsupported production placement: v5p-32 in us-east5-a`.
  - Cause: `regional_plan.resolve` starts from the last attempt's resolved plan, so the workers got the original v6e-32 `capacity_policy` (no `accelerators`). Their `layouts.LAYOUTS` then contained only v6e-32.
  - Fix: `layouts.apply` now always overlays the current plan's `capacity_policy`. Controller restarted 00:33 with the new code_sha.
  - None of these attempts was a training failure. The per-instance counter still reads 7.
- **2026-10-04 00:35. User-requested duplicate on the v5p-64.** The user asked for SFT-80 to run concurrently on `rebecca-jobman-east5-v5p64-extra-202609-rbc570e36bebb94ad8b9e` ("fine to be doing the same training").
  - Run directory: `../sft80-rlvr-beta0-v5p64-20261004`.
  - Jobman experiment: `gemma4-26b-a4b-gsm8k-sft80-rlvr-beta0-v5p64-20261004`.
  - Controller unit: `gemma-grpo-sft80-rlvr-beta0-v5p64.service`.
  - Separate run name, checkpoint root and W&B run: `gemma4-sft80-rlvr-beta0-v5p64-20261004-r1`.
  - Same recipe and data. The v5p-64 layout is FSDP16×TP2 with micro 8, so the effective batch stays 32×8.
  - TPU name filters do not overlap: the original controller takes v6e-32/v5p-32 only, the duplicate takes v5p-64 only.
  - Both start fresh from SFT checkpoint 80. The original run's 6 steps had no checkpoint and are lost.
- **2026-10-04 01:05. Checkpoint cadence 25 → 5 optimizer steps (user request), keep 2, in `rebecca_east5`.** Applies to both SFT-80 placements.
  - Measured size: 255.6 GiB in 669 objects (SFT-160 `actor/73`).
  - Storage is bounded by keep=2, about $0.37/day per run at $0.020/GB-month. The extra saves cost cents.
  - `layouts.apply` now also overlays `checkpoint_period` and `max_num_checkpoints_to_keep` from the current plan, because `resolve()` carries the previous attempt's command.
  - Both attempts were still restoring at step 0 (`3695e2c1dd61` on the v5p-32, `1b29b6133e08` on the v5p-64). They were stopped deliberately at 01:06 so the new cadence takes effect; no optimizer progress was lost.
  - On the v5p-32, the failure counter's increment to 8 is this deliberate stop, not a training failure.
- **2026-10-04 10:15 UTC. The SFT-80 v5p-64 duplicate (`576ea36a3c80`) completed: step 153 of 153.**
  - All workers exited with code 0. The controller then read the final checkpoint metadata and exited.
  - Final full-state checkpoint: `gs://rebecca_east5/afterpretraining/grpo-gsm8k/gemma4-sft80-rlvr-beta0-v5p64-20261004-r1/gemma4-sft80-rlvr-beta0-v5p64-20261004-r1/checkpoints/actor/153`, metadata sha256 `610c3056…`. It is uploaded but not restore-verified.
  - Timing: step 1 at 02:21 UTC, about 7 min/step at first and about 2.5–3 min/step from about step 15. Mean completion length fell from about 1,300 to about 270 tokens, while `check_numbers` stayed at about 0.8.
  - Checkpoint saves blocked training for about 4.5 s, and the upload took about 43 s in the background.
  - W&B: https://wandb.ai/yec01764/gsm8k-grpo-maxtext-tunix/runs/gemma4-sft80-rlvr-beta0-v5p64-20261004-r1
  - The SFT-80 v5p-32 placement (`d044b90cf16d`) continues: step 65 at 10:15 UTC.
- **2026-10-04 ~14:20 UTC. SFT-80 v5p-32 placement stopped by the user.** The v5p-64 duplicate had already completed. The placement was at step 113 (attempt `5f2c14b6c02d`, on replacement TPU `…r37305674011278aa758e`).
  - The controller unit is stopped and disabled, and the workers are stopped. The claim is released and the experiment lifecycle is PAUSED.
  - Its checkpoints in `rebecca_east5` are preserved.
- **2026-10-05 06:13 UTC.** The controller VM rebooted at 06:12 UTC, and the two completed training controllers (SFT-160 v5p-32 and the SFT-80 v5p-64 duplicate) started again because their units were still enabled.
  - Both only looped on "external claim was completed or superseded", so no TPU was launched.
  - Both units are now stopped and disabled, as completed work. Their completion records and checkpoints are unchanged.
