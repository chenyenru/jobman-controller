# Decode batch scaling + phased decode window (2026-10-12 06:49-07:07 UTC, dev-opt3 tree 4ba58df51b6f)

Rollout layout as production (fsdp4 per host, cache 5120, prompt 1024, T=1, KV write shared_cond), rank 0 (worker 1):

| batch | window | decode ms/step (warm) | row tokens/s per host | note |
|---|---|---|---|---|
| 8 | off | 5.86 | 1365 | |
| 16 | off | 7.20 | 2221 | |
| 32 | off | 8.99 | 3561 | |
| 64 | off | 13.21 | 4846 | production; chunk 57.15 s for 4095 steps |
| 64 | 1024 | 16.15 | 3964 | phased decode (QWEN3VL_DECODE_WINDOW=1024): 22% SLOWER -> dropped |
| 128 | off / 1024 | - | - | prefill OOM: jit__prefill_model_fn needs a 67.4 GB reservation (vision 131072 patches + 128x1024 prefill) |

- Step cost ~4.7 ms fixed + ~0.13 ms per row -> most of the step scales with live rows.
- Greedy check, window 0 vs 1024, 16 prompts x 2048 tokens on every host: 16/16 rows identical, max |dlogp| 0.0 (TPU), so
  the slice is exact; it is just slower (the per-phase cache slice is not free).
- "Decode early exit" (handoff step 2) already exists: while_loop cond has jnp.any(~done). Every 64-row chunk still runs all
  4095 steps because ~20-29% of rows are truncated at 4096 (P(no truncated row in 64) ~ 0).
- Simulation with v2 lengths (2,688 prompts x 8; mean 2182 tokens, 28.7% truncated), per host 6 chunks of 64, slowest of 8 hosts:
  full 324.6 s decode per rollout step; per-chunk compaction to 32/16/8 rows: 286.4 s; merging survivors of chunk PAIRS into
  one 64-row batch (2 caches resident, ~+12 GB/chip): 239.6 s; triples 228.0 s; all 6 chunks 213.9 s (does not fit in HBM).
  Merging requires per-row sampling keys (sampler row_seeds path) so a row's samples do not depend on batch composition.
- Rollout batch 128 is blocked by prefill memory; would need chunked prefill.
