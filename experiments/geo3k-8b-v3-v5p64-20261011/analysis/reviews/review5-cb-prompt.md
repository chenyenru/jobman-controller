# Review 5: continuous batching (ring KV cache) for Qwen3-VL-8B Geo3K GRPO training rollouts

You are reviewing a code change READ-ONLY. Do not modify any file. Report defects with file:line, a concrete failure
scenario, and severity (blocking / should-fix / nit). Also say explicitly what you checked and found correct.

## Context
- Experiment dir: /home/rebecca/geo3k-8b-v3-v5p64-20261011 (v3 is PAUSED; production code = source/, merged branch
  geo3k-v3-opt-20261012 @ b60c3cc). Goal/correctness gate: analysis/GOAL.md. Prior state: analysis/OPTIMIZATION-HANDOFF-2.md.
- New dev tree: dev-opt4/source (local git; commit deabfd8 = production code, 9d6d8f4 = this change).
  Full diff: analysis/reviews/cb-review.diff (also `git -C dev-opt4/source diff HEAD~1 HEAD`).
- Generation (rollout on the slowest of 8 hosts, ~300 s of a ~530 s rollout step) is the largest phase. Today each host
  decodes 6 chunks of 64 rows (384 rows, 4096 max new tokens, prompt left-padded to 1024, cache 5120) as 3 grouped pairs
  (QWEN3VL_DECODE_GROUP=2: two batches in lockstep, survivors merged into one batch). Every 64-row batch contains a
  truncated row, so each batch runs ~4095 steps while most slots are finished.
- Simulation with v2 lengths (analysis/cb-sim/sim2.py, cost model 4.7 ms + 0.13 ms/row/step): continuous batching with
  128 slots, admission groups of 16, tail compaction -> ~ -25% generation on the slowest host (288 -> 214 s).

## Design (sampler.py `_decode_continuous`, `_ring_*`, `generate_continuous_with_tokens`)
- Pool of S slot rows over a ring KV cache of length C = cache_size. One shared absolute step counter t; every row
  writes slot t % C (the existing single-slice shared KV write applies, end_index set to the cursor each step).
- Row r holds local token index i at slot (offset[r] + i) % C; offset = t_admit - seq_len. A row needs at most
  prompt + max_new <= C slots, so it never overwrites itself.
- Decode mask: new model kwarg `decode_validity_mask_only=True` drops the `slot <= end_index` causal bound; the per-row
  slot validity mask (token_valid_mask in slot space) alone selects keys.
- Sampling: per-row keys (row_seeds, as grouped decode); `_sample_token` now accepts a per-row step vector; each row uses
  its local step (t - offset), so its key chain equals decoding it alone (same as grouped decode / batch decode).
- Admission: groups of K rows are encoded+prefilled normally (_start_generation: cache of size C, prompt at slots
  0..seq_len-1, first token at seq_len); each slot-axis array is padded to C, rotated by (t - seq_len) % C and merged
  into free slot rows (per-array jitted where/take with donation, like the existing _merge_states).
- Finished rows (stop token, or local index total-1 reached) are frozen: token/valid/logprob writes are masked by `live`;
  logits of non-live rows are zeroed. Rows are harvested at segment ends (host reads `done`), rolled back to local
  layout and trimmed by the existing _finish_generation.
- When nothing waits for admission, the pool shrinks (halving) to the live rows, down to min_slots.
- Rollout adapter `generate_continuous`: rows of all requests in admission groups of K; vision inputs padded to the
  per-row share of the hard caps (one prefill shape). Runtime: `generate_in_chunks(..., continuous=True)` uses it when
  QWEN3VL_DECODE_CB_SLOTS > 0 (default 0 = off); only the training rollout call in runner.py passes continuous=True;
  held-out eval (parity_eval) is unchanged.

## Evidence so far
- CPU (worker 7): tests/continuous_decode_test.py + continuous_runtime_test.py + existing group_decode, decode_group_runtime,
  vanilla_rollout, kv_write, causal_mask tests: 70 passed (analysis/cb-cpu/dev-opt4-cb1.log). Every CB row equals its
  group decoded alone by the batch decode loop (tokens, stop flag exact; logprobs 1e-5), incl. ring wrap, slot reuse
  at wrapped offsets, compaction, greedy, total < ring.
- TPU check queued (analysis/cb-check): 384 rows/host, grouped vs CB with the same seeds (row agreement, length and
  truncation statistics, warm wall time).

## Please check in particular
1. Ring indexing/off-by-one: the slot consumed vs written each step, offset at admission, the done condition vs the batch
   loop's `decoding_step < total - 1`, harvest roll direction, rows admitted already done, max_new == 1.
2. Mask correctness: can a row ever attend to another occupant's stale slot, a not-yet-written slot, or miss its own?
   (validity is reset on admission because the whole slot row is replaced by the rotated, zero-padded prefill row.)
3. RNG equivalence: per-row step vector in `_sample_token` vs the old scalar fold_in (also used by grouped decode and
   the scalar-key path); the step value a row sees at each local index.
4. Sharding/compile behaviour on a 4-chip local FSDP mesh: pool arrays start uncommitted (except the KV cache, created
   with the prefill cache's NamedSharding); admission/compaction pin out_shardings only for multi-device arrays. Risk of
   device-set mismatches, recompiles every admission, or HBM spikes (S=128 pool = 2 x 64-row caches ~24 GB/chip).
5. Anything that changes the sampling distribution or the behaviour logprobs used by the trainer.
6. Runtime/adapter: request regrouping order, prompt token shapes, vision caps scaling, eval left unchanged.
