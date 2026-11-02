# Grouped decode TPU equivalence (2026-10-12 09:14-09:18 UTC, dev-opt3 sampler 8fa7998941f0)

Two 64-row chunks per host (real Geo3K prompts x 8, T=1, real stop tokens, 1024 new tokens, per-row seeds):
alone (rollout.generate with row_seeds) vs grouped (rollout.generate_group, 256-step segments, survivors merged).

- 4/8 hosts: 128/128 rows identical, max |dlogp| 0.0.
- 4/8 hosts: 111-119/128 rows identical; every divergence starts at completion position >= 769, i.e. after the merge at
  the 768-step segment boundary. On the common prefix mean |dlogp| 1.6e-4..2.9e-4, max 0.22-0.34 (~2 bf16 logit quanta).
  A merged row's logits differ by bf16 batch-position effects; at T=1 that occasionally flips a sampled token.
- Time for the two chunks: alone 78.8-96.1 s, grouped 62.6-66.2 s (-30%).
- Conclusion: same sampling distribution; recorded behaviour logprobs are those of the sampled tokens under the grouped
  computation. Per-row seeds approved by the user (2026-10-12).
