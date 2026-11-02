# Review 5 (Fable, read-only) of dev-opt4 9d6d8f4 continuous batching — 2026-10-12 ~22:15 UTC
Verdict: no blocking defect (ring indexing, mask, RNG, done/harvest, compaction verified). Should-fix:
- S1 first admission's prefill state (KV cache ~0.75 GB/chip) kept alive via `first` for the whole rollout.
- S2 no guard that slots/min_slots divide the local FSDP axis (4) and min_slots <= slots.
- S3 tests: generate_continuous_with_tokens end-to-end untested on CPU; multi-device sharding branches only TPU-tested;
  max_new_tokens 1/2 not deterministic; rotated-cache validity-mask test missing.
Nits: N1 dead-row zero logits make top_p<1 rejection loop retry more (production top_p=1.0); N2 images None decided from
request 0 only; N3 extra compiles (ring loop x2 + per compaction size, 16-row prefill shape) to record; N4 record CB params.
Full text: delivered in session transcript (subagent report), summarized here; findings resolution below.
## Resolution
(see later entries)
- Fable S1 fixed (cf3c2fc): `first` keeps only rows/devices/eos/static key. S2 fixed: slots/min_slots multiples of local
  devices, 0 < min_slots <= slots; Codex #2 extended it (compaction halves only to device-divisible sizes,
  `_ring_compact_size`, tested). S3: added rotated-cache mask test (4 shifts), max_new 1/2/3, validation tests; the
  end-to-end generate_continuous_with_tokens path is exercised by the TPU check (analysis/cb-check), not on CPU.
  N1 accepted (top_p=1.0 in production; noted). N2 fixed (all-or-none images, Codex #5). N3/N4: record compiles + CB params.
- Codex review: analysis/reviews/review5-cb-codex.log (5 should-fix, no blocking). #1 = Fable S1 (fixed). #2 fixed.
  #3 fixed (segment_steps >= 1, 0 < min_slots <= slots validated up front, tested). #4 fixed (CB dispatch before the
  num_splits == 1 early return, tested). #5 fixed (mixed images rejected both orders, tested). CPU: 106 passed, 1 skipped
  (analysis/cb-cpu/dev-opt4-cb3.log).
