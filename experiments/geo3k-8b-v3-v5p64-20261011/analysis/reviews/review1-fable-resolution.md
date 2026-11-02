# Review 1 (code, branch fc72292) - Fable findings and resolutions (2026-10-12)

1. MEDIUM grouped decode keeps a merged-away batch alive (stale `still`/loop-variable aliases) - CONFIRMED, FIXED
   (sampler._decode_group: `live, still = still, None; state = owners = done = None`).
2. LOW grouped decode + paged decode unsupported - FIXED: explicit ValueError; test added.
3. LOW GC left disabled after an in-process exception - MITIGATED: re-enable at the start of each rollout step
   (process exits on such errors today).
4. LOW silent fallback when QWEN3VL_DECODE_GROUP does not divide num_splits - FIXED: warning; test added.
5. INFO prompt_index at mb2 named only the first row; stale "one row per host" comment - FIXED.
6. INFO grouped decode lost the decode heartbeat - FIXED (group_decode_jit_execute heartbeat).
Missing tests added: 3-batch merge chain, every row harvested exactly once, paged rejection, fallback warning.
Open (tracked in GOAL.md): mb2 correctness beyond the LM head; grad-sharding out_shardings not asserted;
zero-image rows in multi-row micro-batches (unreachable for Geo3K).
