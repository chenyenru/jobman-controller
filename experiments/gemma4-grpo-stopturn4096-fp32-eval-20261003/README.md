# Gemma 4 GRPO fp32 stop-turn: step-233 GSM8K held-out eval

- **Jobman experiment:** `gemma4-grpo-stopturn4096-fp32-eval-20261003`. Service: `gemma4-grpo-stopturn4096-fp32-eval-20261003.service`.
- **Request:** the user, on 2026-10-03, asked for the GSM8K held-out (test) eval only on `zhuangl-v5p-64` once step 233 was done.
- **Checkpoint:** `gs://rebecca_central1/afterpretraining/grpo-gsm8k/gemma4-grpo-stopturn4096-fp32-v5p64-20261001-r1/gemma4-grpo-stopturn4096-fp32-v5p64-20261001-r1/checkpoints/actor/233`. It is read in us-central1 only. The fp32 master weights are evaluated in bf16.
- **Protocol:** unchanged from the earlier GRPO and SFT evals: GSM8K test (1,319), zero-shot chat, greedy decoding, 6,144 new tokens, 2,048 prefill, stops [eos, `<turn|>`], bf16. On this run the decode batch is 8 (per-device batch 0.25 × 32 devices).
- **Origin:** cloned from `gemma4-grpo-stopturn4096-eval-20260925`. The changes were the step, the checkpoint source, GSM8K only, and an explicit-node v5p-64 launch path gated on the training controller's verified step-233 `completion.json`.

## Outputs

Each row includes `completion_token_ids` and the new `completion_logprobs`, which is the log-prob of each greedy token aligned to its ID, kept for later analysis.

## Incidents

1. **Missing `restore_hf.py`.** Staging failed because the cloned directory lacked `restore_hf.py`, which was copied from `gemma4-grpo-eval-20260922`.
2. **Attempt `9ba3b5ff` (10:05 UTC) crashed on its first batch.**
   - **Symptom:** worker 1 failed with `RuntimeUnexpectedCoreHalt`, "unexpected peer ... different launch id". Workers 2–7 hung in collectives. These were stopped at 12:45 UTC.
   - **Cause:** MaxText's `OfflineEngine` frees decode slots in a per-host background detokenization thread, so each host can choose prefill or decode on its own timing.
   - **Fix:** `worker.py` now drains detokenization synchronously before every scheduling decision. Scheduling only; greedy outputs are unchanged. The previous version is kept as `worker.py.before-sync-detok`.
3. **Attempt `bc04ed7d` (12:47 UTC) failed on all hosts at the first decode step.** This happened after the synchronous-detokenization fix, so the hosts were then in sync. The decode batch of 8 (0.25 × 32) is sharded over `fsdp`×`expert` (16) in the MoE `sparse_matmul`, and 8 is not divisible by 16. `per_device_batch_size` changed from 0.25 to 0.5, giving a decode batch of 16. Minishards still hold 8 questions and the spare slots stay empty, so greedy outputs are unaffected.
4. **Throughput change at 13:20 UTC.** Attempt `db075952` scored shard 0 (6/8 correct, 1 truncated) in about 17 minutes. With only 8 of 16 slots used and each shard bound by its longest completion, the full set would have taken about 45 hours. So:
   - Questions 0–15 keep their two 8-question shards; the second was in flight.
   - From question 16 on, shards hold 32 questions: `per_device_batch_size` 1.0, giving 32 decode slots.
   - `db075952` drains after shard 8, and a new worker takes the 32-question shards.
   - Greedy outputs do not depend on batch size. The protocol's `batch` field, and hence its hash, differs between the two shard sizes, and both hashes are kept per shard. The previous files are `*.before-batch32`.
5. **One-question shards (user, 19:35 UTC).** 32-question shards were taking about 78 minutes each, because each waits for its looping 6,144-token samples. The shard rules are now 0–15 at 8, 16–207 at 32 (176–207 was in flight), and 208 onward at 1 question.
   - `per_device_batch_size` 0.5, so the decode batch is 16, a multiple of `fsdp`×`expert`; only one slot is used.
   - Worker `9f34c6` drains after shard 176, and a new worker takes the one-question shards.
   - Greedy outputs do not depend on batch size. The previous files are `*.before-1q`.
6. **Worker `9f34c6` died in shard 176.**
   - **What happened:** the eval unit on host 3 died at about 15:21 UTC. The kernel journal shows "healthAgent invoked oom-killer ... Out of memory and no killable processes", still recurring at 19:37 with only 4 of 440 GB used, so it looks like a host or agent issue. Host 0 then hit `SLICE_FAILURE_CHIP_DRIVER_ERROR` at 15:22, and the other hosts hung. The controller kept reporting EVALUATING because some units were still active. That 4-hour stall was found at 19:38.
   - **Action:** hung units were stopped at 19:40. Shard 176 (32 questions) is redone, and one-question shards follow.
7. **Paused by the user at 20:25 UTC** at 209/1319 (114 correct, 75 truncated). `zhuangl-v5p-64` now runs only the RL-prompt eval. Partial results stay in `results/233/gsm8k`.
