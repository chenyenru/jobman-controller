# On-policy correctness vs a true fp32 reference (2026-10-12 11:09-11:39 UTC, dev-opt3)

Reference: fp32 master params used directly, vision modules in fp32, highest matmul precision, mb1 per row.
2 real Geo3K rows/host (own ragged images), natural-language completions 1500/1100 tokens, bucket 3072 (and 4096).
Behaviour logps = reference logps (on-policy), advantages +1/+0.5, token-mean, grads sharded like params.

| | logits bf16 | logits f32 (QWEN3VL_LOGITS_F32=1) |
|---|---|---|
| grad rel. error vs fp32: mb1 / mb2 / mb1 bucket 4096 | 0.298 / 0.331 / 0.286 | 0.298 / 0.334 / 0.286 |
| logp mean abs error, mb1 (15 of 16 rows) | 0.0015-0.0041 | 0.0014-0.0039 |
| logp mean abs error, mb2 | 0.057-0.060 | 0.0016-0.0035 |
| logp mean abs error, mb1 bucket 4096 | 0.0016-0.0033 | 0.0014-0.0025 |

- C1 PASS with f32 logits (all configs <= 0.004 mean, except one outlier row below); mb2 FAILS without f32 logits.
- C2 PASS: mb2 gradient error 1.12x mb1's (criterion <= 1.5x). The absolute bf16-vs-fp32 gradient error (~0.30,
  cosine ~0.955) is the same for every configuration: a property of bf16 training, not a regression. Part of it comes
  from the outlier tokens: with behaviour logps from fp32, their bf16 ratios fall far outside the clip range.
- C3 PASS: padding (bucket 4096 vs 3072) is inert: same gradient error (0.286 vs 0.298) and logp error. The earlier
  "12% floor" came from an ill-conditioned test (behaviour logps = -1, ratios outside the clip range).
- C5 (SUPERSEDED by correctness2/RESULTS.md: not a near-tie; HF fp32 == ours, HF bf16 also misses by nats)
  Original note: EXPLAINED (inherent bf16 sensitivity): rank 4 row 0 repeats "Round to the nearest" many times; at " nearest" bf16
  logps differ from fp32 by up to 10 nats in both directions, identically for mb1, mb2 and f32 logits, and differently
  between buckets 3072 and 4096 (both bf16) -> a near-tie between copy hypotheses flips under bf16-level perturbations.
  All other rows' worst tokens are within ~0.3 nats. Real rollouts can contain such repetition (v2's collapse did).
