# Decoder remat modes (QWEN3VL_REMAT), 2026-10-12 12:53-13:17 UTC, dev-opt3 6bd23eb

5120 bucket, xla attention, equal 512x512 images, QWEN3VL_LOGITS_F32=1, gradients sharded like params.
| mode | mb1 s/row (pipelined+build) | mb2 s/row | note |
|---|---|---|---|
| block (default) | 0.790 | 0.660 | bench peak 76.9 GiB (cumulative) |
| dots (save non-batched matmul outputs) | 0.761 (-3.7%) | 0.642 (-2.8%) | |
| none | 0.736 (-7%) | OOM (program needs 89.96 GB) | |
Gradient norms/losses equal across modes to bf16 rounding (CPU tests: identical in fp32).
Decision (5% stop rule, training phase): keep `block`; at mb2 the best usable gain is 2.8%. Code stays opt-in.
