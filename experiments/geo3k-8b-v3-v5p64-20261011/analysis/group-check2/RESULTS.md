# Grouped decode check v2 (C7, review-2 fixes) - 2026-10-12 12:44-12:52 UTC, dev-opt3 (sampler 7959a2970564), f32 logits

Two 64-row chunks per host, real Geo3K prompts x 8, T=1, real stop tokens, 4096 new tokens, per-row seeds.
(a) each chunk alone, (b) grouped (merge step recorded), (c) control: chunk 0 alone with rows in reverse order (no merge).
- All 8 hosts merged once, at completion position 768 (6 hosts) or 1024 (2 hosts).
- Grouped vs alone: the batch that receives the other batch's rows stays bit-identical (64/64, dlogp 0). Merged-in
  rows: 40-63/64 identical; every divergence starts after the merge (>= 774); post-merge-only dlogp mean 3.4e-5 to
  1.8e-3, p99 <= 0.038, max <= 0.34.
- Permuted control (no merge, only slot order changed): 5-24/64 rows identical, divergence from token ~5,
  dlogp mean 0.0048-0.0071, p99 ~0.08, max <= 0.56.
- => a row's numerics depend on its batch slot in the plain sampler already; grouped decode perturbs less than an
  arbitrary reordering of the batch. Same sampling distribution; behaviour logps are those of the sampled tokens.
- Time for 2 x 64 rows x 4096: alone 161-184 s, grouped 103-108 s (-38%).
