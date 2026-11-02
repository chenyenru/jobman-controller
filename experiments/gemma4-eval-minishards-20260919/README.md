# Gemma evaluation minishards

The persistent `gemma-eval-minishards-20260919` user service assigns atomic eight-example shards to existing READY, device-idle Europe v6e-8s. A worker keeps its model loaded between shards. Completed examples are collected by checkpoint, dataset, and index; an outstanding lease is reassigned only after positive worker/cloud absence and Jobman fencing. A deterministic worker failure pauses that checkpoint for diagnosis; three recovery failures without progress pause retries.

The queue contains SFT checkpoints 160, 233, and 80 on GSM8K test and MATH-500, plus the original base model on GSM8K test. All use zero-shot chat, greedy decoding, 6,144 new tokens, corrected turn stopping, and the verified attention-cache fix. The base job is gated on integrity-verified public uploads of all three training checkpoints. Once that gate opens, it receives priority at a completed-shard boundary.

`summary.json` contains deduplicated totals. `results/STEP/DATASET/` holds the original protocol and collected shards; completed datasets receive `summary.json` and `generations.jsonl`. Every worker has a versioned execution manifest and its own W&B run. The migration preserved 248 previously completed examples and their original protocol hash.

`runtime-bundle.json` pins a private, same-region runtime cache. `gemma-checkpoint-upload-supervisor-20260919` backs up generation-pinned source inventories, upload operations, and receipts; it can resume publication on a prepared replacement after the old TPU is confirmed absent. No TPU allocation, unrelated workload interruption, or cross-region bucket copy is performed.

The superseded serial evaluation and base launcher are stopped. Jobman experiment `gemma4-eval-minishards-20260919` points to `controller.py`; live board observers recognize both evaluation workers and the v6e-16 RLVR adapter.

Validation: queue fencing/upload-gate/protocol rejection regressions passed; both v6e-8 workers produced measured inference progress; the live board observer accepted their activity.
