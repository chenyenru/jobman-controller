# Review 1 (code, branch fc72292) - Codex findings and resolutions (2026-10-12)

1. P1 grouped decode with paged KV caches selects the wrong axis - FIXED: grouped decode rejects paged decode
   (same as Fable #2); test added.
2. P2 grouped requests could inherit another request's stop set / sampling settings - FIXED: ValueError unless
   eos ids and sampling statics match across requests.
3. P2 update_check logged the compatibility alias ratio_mean, unweighted on the first micro-batch (2 - 1/N for
   all-ones) - CONFIRMED (pre-existing in tracking.merge_objective_aux) and FIXED: aliases weighted from the first
   micro-batch; log line uses metric_ratio_sum / metric_token_count; test added. W&B already used the sum.
4. P2 (pre-existing) generate_in_chunks fallback mutates rollout_config.seed and may not restore it on error - FIXED:
   try/finally restores the seed.
Risks noted (tracked in GOAL.md): accumulator sharding/donation not asserted at runtime; 8-host GC soak; TPU numerical
parity for ragged vision (being measured: correctness bench); f32-logit backward coverage.
