# LABELED VARIANT: fp32 stop-turn GRPO step 233, GSM8K held-out eval with the RL training prompt

- **Jobman experiment:** `gemma4-grpo-stopturn4096-fp32-eval-rlprompt-20261003`. Service: `gemma4-grpo-stopturn4096-fp32-eval-rlprompt-20261003.service`.
- **Request:** the user, on 2026-10-03, asked to run this after the standard-protocol eval (`../gemma4-grpo-stopturn4096-fp32-eval-20261003`) finishes on `zhuangl-v5p-64`. Results are reported separately from that eval and must not be mixed with it.

## Why

Under the standard eval prompt (plain question, no system prompt), this RL checkpoint, which was trained from base with the RL prompt, often never emits `<turn|>`. It loops "The answer is N." until the 6,144-token limit: 14 of 32 in shard 16.

## The only change from the standard eval

The user turn is the RL training system prompt from `gsm8k_rl_messages.json`, with tags filled as in `rl_gsm8k_gemma4_26b_a4b_common.yml`, then a blank line, then the question:

> You are given a math problem. Solve it carefully. Put your reasoning between <reasoning> and </reasoning>. Then put only the final numerical answer between <answer> and </answer>.

## Unchanged

Checkpoint `actor/233`, the SFT chat template, greedy decoding, 6,144 new tokens, 2,048 prefill, stops [eos, `<turn|>`], bf16, numeric extraction (`####`, then `\boxed`, then the last number), and the scorer.

## Protocol record

The protocol records `prompt_variant=rl_training_system_prompt` and `rl_system_prompt`, so its hash differs from the standard eval's.

## Run setup

- **Shards:** 32 questions each (`per_device_batch_size` 1.0).
- **Gate:** it launches only when the standard eval has all 1,319 results and all of its workers are retired.
6. Uses one-question shards throughout (user 2026-10-03), decode batch 16 with one slot used.
7. **Standard eval no longer a gate (user, 20:25 UTC).** `zhuangl-v5p-64` runs only this RL-prompt eval. The standard eval is paused at 209/1319, and its results are kept.
8. **32-question shards from question 13 (user, 21:40 UTC).** The RL prompt stops cleanly at about 300 tokens, so one-question shards were dominated by per-shard overhead (about 85 s each). Shards 0–12 are one question each, then 32 per shard (`per_device_batch_size` 1.0). Worker `727843` drains after question 12.
