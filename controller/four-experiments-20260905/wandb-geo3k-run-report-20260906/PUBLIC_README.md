# Qwen3-VL 2B Geo3K vanilla-JAX GRPO status

Observed on 2026-09-06 UTC.

- Target: 248 optimizer steps (15 epochs).
- Latest controller-verified progress: optimizer step 36.
- Latest durable full-state checkpoint: optimizer step 20.
- Current state: interrupted; replacement capacity is pending.

Exact reward values are unavailable. W&B metric logging was disabled for the
training run, and the reward summaries were present only in ephemeral worker
stdout that was lost with the interrupted TPU. The artifact does not estimate
or invent missing reward values.
