Review request (read-only; do not modify files, do not run anything on a TPU or network).

Repository: /home/rebecca/repo/qwen3vl-tpu-geo3k-v3-opt (branch geo3k-v3-opt-20261012).
Review the code change `git diff 9508094 fc72292` (plus the uncommitted fix in tests/grpo_core_test.py) and the newer
working copy in /home/rebecca/geo3k-8b-v3-v5p64-20261011/dev-opt3/source/qwen3vl/grpo/runner.py (adds an
`update_check` log line). Context: Qwen3-VL-8B GRPO trainer on a multi-host TPU v5p-64 (8 hosts x 4 chips, JAX 0.9.2,
flax nnx). All changes are opt-in via environment flags. Correctness matters more than speed.

Changes to review, each with the claim it must satisfy:
1. runner.py QWEN3VL_GC=update: gc unfreeze/collect/freeze/disable before the optimizer updates, collect+enable after,
   logical_grads=None after apply. Claim: no change to results; no device-memory leak; no deadlock or host divergence
   across the 8 SPMD hosts (every host runs the same collectives in the same order).
2. runner.py _completion_micro_specs: row-list micro-batches. Claim: micro-batch 1 gives exactly the old order; for
   micro-batch > 1 rows are a partition of the logical batch and every host has the same micro-batch size schedule.
3. training.py QWEN3VL_GRAD_SHARDING=param: gradient tree constrained to the parameter partition specs inside the jitted
   accumulate step. Claim: same gradient values (up to reduction order); the donated accumulator keeps that sharding;
   the optimizer update is unaffected.
4. sampler.py: generate_with_tokens split into _start_generation/_decode_to_end/_finish_generation (claim: identical
   behaviour) and _decode_group/generate_group_with_tokens (lockstep 256-step segments; survivors of two batches merged
   into the finished slots of one via per-array jitted select with donation and pinned out_shardings). Claims: every
   row's tokens/logprobs/termination equal decoding its batch alone with the same per-row keys, up to bf16
   batch-position numerics; merged rows share the KV cursor; filler rows never leak into outputs; no use-after-donation;
   all rows are harvested exactly once.
5. qwen3vl_vanilla_rollout.py generate_group/row_seeds and runtime.generate_in_chunks QWEN3VL_DECODE_GROUP: claims:
   output order and per-chunk seeds unchanged; rollout_config not mutated across requests; vision targets per chunk.
6. vision.py split_vision_rows/pad_vision_rows/row_vision_shapes + runtime per-row target resolution + runner
   per_row branch (completion micro-batch > 1 with ragged images). Claim: each row's vision input equals micro-batch 1's
   padded input for that row; pad patches isolated; text/vision ownership preserved across the FSDP global batch.
7. runtime ACTOR_VISION_MIN_PATCHES and model QWEN3VL_LOGITS_F32 (float32 LM-head output). Claims: padding-only change;
   f32 logits change only rounding.

Please report concrete defects with file:line and a failure scenario, ranked by severity; separately list risks you
could not rule out and tests that are missing. Be terse.
