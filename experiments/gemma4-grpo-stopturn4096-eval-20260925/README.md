# Gemma4 GRPO stop-turn restart: step-35 eval

Jobman experiment `gemma4-grpo-stopturn4096-eval-20260925`, service `gemma4-grpo-stopturn4096-eval-20260925.service`.
Cloned from `gemma4-grpo-eval-20260922`, which was user-paused 2026-09-22 because its run was superseded. Only the experiment ID, the step list and the checkpoint source changed.

Checkpoint: training `gemma4-26b-a4b-gsm8k-grpo-stopturn4096-20260922`, optimizer step 35, model_params only.
The trainer keeps only its last 3 per-step checkpoints, so step 35 was pinned on 2026-09-25 by a server-side copy within the same bucket (rebecca_east5 -> rebecca_east5, both US-EAST5; 121 files, 39.4 GB, CRC32C-verified):
`gs://rebecca_east5/eval-pins/gemma4-26b-a4b-gsm8k-grpo-stopturn4096-20260922/actor/35/` (PIN_MANIFEST.json alongside). It costs about $0.80/month of storage; delete it after the eval completes if not needed.

Protocol: unchanged from the prior GRPO/SFT evals. GSM8K test (1319) + MATH-500, zero-shot chat, greedy decoding, 6144 new tokens, 2048 prefill, stop ids [eos, <turn|>], bf16.
The run trains with a 4096 context, but the eval budget is kept at 6144 for comparability.

Capacity: us-east5 rebecca v6e-32 only (the checkpoint is read in its own region). The launch is gated by the existing v6e-32 training-priority policy.
