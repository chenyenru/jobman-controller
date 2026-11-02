# Micro-batch 2 numerics on real ragged images (2026-10-12 09:01-09:23 UTC, dev-opt3)

bench_mb2_check.py / bench_mb2_diag.py: 2 real Geo3K rows per host with their own images, natural-language completions
(1500 / 1100 tokens), bucket 3072, GRAD_SHARDING=param, vision bucket floor 1024.

- Host-side encodings (worker 7 CPU, encode_diff.py): mb2 rows are identical to the mb1 encodings (tokens, masks,
  M-RoPE positions, pixels, every vision-grid field after split_vision_rows).
- Per-token logps, mean |d| (max): mb2 row vs same row as mb1: 0.059-0.081 (0.21-6.2). Floor (mb1 bucket 3072 vs 4096):
  0.0017-0.022 (0.22-9.6). mb1 recomputed: 0.0 (deterministic).
- Same row duplicated in mb2 ([0,0]) == mb2 [0,1] row 0 exactly; [0,1] vs [1,0] exactly equal -> no cross-row leakage; the
  difference is the batch-2 program vs the batch-1 program.
- Vision features mb2 vs mb1: mean |d| 0.002-0.004, max 0.06-0.27 (feature scale ~0.14).
- Gradients (advantages +1/+0.5): mb2 vs 2 x mb1 18% relative; floor (bucket 4096 vs 3072) 12% relative.
- Open: which program is closer to fp32 (bench_mb2_fp32.py).

## fp32 reference (bench_mb2_fp32.py, 09:23-09:28 UTC): mean |d logp| per token vs an fp32-parameter forward
- mb1 bf16: 0.0015-0.0055 (rank 4 row 0: 0.024).  mb2 bf16: 0.058-0.073 on every host and row (~15x worse).
- fp32 mb2 vs fp32 mb1: 0.0009-0.0019 (rank 4 row 0: 0.012).
- => the bf16 batch-2 program loses precision somewhere (not cross-row leakage, not the per-row vision padding, which is
  exact host-side; vision features already differ mean 0.003). mb2 is NOT merge-ready; find the op (bisect layer outputs).
