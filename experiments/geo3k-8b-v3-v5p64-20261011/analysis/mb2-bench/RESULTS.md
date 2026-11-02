# Micro-batch 2 + gradient reduce-scatter + GC probe (2026-10-12 07:07-07:42 UTC, dev-opt2 training.py becc33f5acb2)

Gradient micro-step at the 5120 bucket, xla decoder attention, full v5p-64 mesh, equal 512x512 images (no vision padding):

| variant | grad sharding (lm_head example) | sync s | pipelined s | pipelined + input build s | per row s | resident HBM GiB |
|---|---|---|---|---|---|---|
| mb1 | P(None,'tp') (fsdp-replicated) | 0.851 | 0.869 | 0.831 | 0.869 | 19.35 |
| mb1 rs | P('tp','fsdp') | 0.802 | 0.840 | 0.781 | 0.840 | 11.79 |
| mb2 | P(None,'tp') | 1.369 | 1.368 | 1.421 | 0.684 | 21.67 |
| mb2 rs | P('tp','fsdp') | 1.569 | 1.314 | 1.319 | 0.657 | 10.84 |

- QWEN3VL_GRAD_SHARDING=param: ~6% faster micro-step at mb1, ~4% at mb2 (pipelined), accumulator memory -7.6/-10.8 GiB.
- mb2 vs mb1: -21% per row (default), -15% per row with rs (0.660 vs 0.781 incl. input build).
- Numerics: rs vs default on the identical 2 x mb1 computation: grad norm 3.20357e-5 vs 3.20338e-5 (6e-5 rel; reduction
  order). mb2 vs 2 x mb1 (advantages +1/-1, token-mean scales 0.5/0.5 vs 1.0): |g_mb2 - g_2xmb1| / |g_2xmb1| = 3.7% in both
  sharding modes (identical in both, so systematic, shape-dependent bf16 numerics, amplified by the +1/-1 cancellation;
  1.8% relative to one row's gradient). Needs a cleaner forward check (per-token logps mb2 vs mb1) before claiming
  equivalence.
- GC probe (frozen heap, GC disabled, forced gc.collect() before/after dispatch): no slowdown (0.847 s/step in all modes);
  JAX's _xla_gc_callback < 0.05 ms. The earlier +0.47 s post-freeze pattern is not reproduced by a forced collection; the
  real-trainer fix (GC off during updates) removes the stalls regardless (analysis/micro-timing-gc/RESULTS.md).
