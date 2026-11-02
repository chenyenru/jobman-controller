# Separate prefill and decode batching — investigation only

No pipeline implementation or live changes have been made. Proposed first trial:
keep the original eight-row prefill/seed groups and combine four groups for one
32-row decode on the same FSDP8/TP1 rollout mesh. Consider decode64 only after
correctness, peak-memory and throughput checks pass for decode32.

## What the old benchmark establishes

`rollout_tuning.py` timed the complete `rollout.generate` call, including image
encoding/tokenization, vision, prefill, sampling, decode and output materialization.
It did not save separate prefill/decode durations. The initial shape-measurement
call was outside that timer. It also changed aggregate vision padding caps with
the candidate batch size and retained earlier JIT variants across batch8/16/32.

The measured totals for the same 32 rows and 128 generated-token limit were
7.06653 seconds at batch8 and 14.99120 seconds at batch16, with token parity
failure at batch16. Batch32 failed specifically during prefill, requesting
6.49 GiB with 5.09 GiB free. These facts **do not prove** that batch16 decode
itself was slower, that prefill caused most of the slowdown, or that batch32
text-only decode cannot fit. The timing decomposition and compiler-memory
contribution are missing. The old test used per-row benchmark seeds, which also
differ from the actual production scalar-key-per-eight-rows seed contract.

Keeping prefill at eight preserves the known working vision buckets and avoids
scaling its live activations with decode batch size. It does not by itself prove
a speedup or fix the observed batch16 numerical divergence: bigger decode
matmuls can still alter bf16 rounding. Larger decode may improve weight reuse
and amortize dispatch, but each sequence still owns independent KV; QK/AV work
and cache traffic scale with sequence count. Full TensorCore utilization is not
guaranteed by increasing this batch size.

## Existing boundaries and a concrete implementation plan

Source locations below refer to the immutable `geo3k-profile-source` tree.

1. Split `Qwen3VLSampler.generate_with_tokens` into reusable preparation and
   finalization boundaries while keeping its current public behavior as their
   composition. Preparation already ends with `_prefill` returning a complete
   `_SamplingState` (sampler.py:435–568). It should return that state plus the
   original encoded prompt tokens, prompt width, EOS IDs, and metadata needed
   by the existing finalizer. The finalizer is sampler.py:940–985 and must retain
   `_trim_generated_row` and raw sampled-logprob alignment exactly. Keep
   `include_logits=False`; only sampled logprobs are needed.
2. Preserve runtime.py's original `chunk_size=8`, vision-target computation,
   and seed assignment `base_seed * 1000 + original_chunk_index` (lines649–805).
   Add a separate decode-batch control, initially disabled/default8; do not
   change `rollout.batch_size` to32 because that changes original chunk indices,
   vision buckets and sampling seeds. Prepare four original eight-row chunks
   consecutively with their exact original images, targets and effective seeds.
   All preparation/decoding in a group must use the same rollout parameter
   version; keep actor synchronization at the existing rollout boundary.
3. Validate the states before packing. `decoding_step` must match (normally1024),
   as must static `num_input_tokens`, `total_sampling_steps`, sampling mode,
   temperature, top-p/top-k and forbidden-token set. Cache tree keys/shapes/dtypes
   and mesh must match. `logits_buffer` must remain None. Concatenate only the
   row-indexed leaves: token_buffer, token_valid_mask, next_position, cache k/v
   and end_index, done, and sampled_logprobs_buffer. A scalar decoding_step is
   shared; original scalar PRNG keys need a separate group-key array.
4. Preserve device ownership while packing. Each B8 state under FSDP8 normally
   places original row i on one device. Group-major concatenation into B32 can
   demand an all-to-all because a standard batch-axis partition wants four
   contiguous rows on each chip. Instead pack `[groups,8,...]` as
   `[8,groups,...]` then flatten to `[32,...]`; each chip keeps its row from
   every original group. Maintain `PartitionSpec('fsdp',None,...)` and the same
   mesh. Verify actual `addressable_shards` indices/devices, rather than assuming
   device ordinal equals row index. Check lowered/compiled communication: a
   naive concatenate can copy/redistribute 10.5 GiB of global B32 cache once per
   combined batch. Any extra copies must be included in peak-memory accounting.
5. Run a dedicated grouped decode loop using the existing model-forward and
   cache-update semantics. Forward all32 rows together. Reshape/interleave logits
   back to `[groups,8,vocab]` for sampling, use each original group's scalar key
   and the original `_sample_token` logic on exactly `[8,vocab]`, then interleave
   sampled tokens into packed row order. Fold keys with the exact original step
   and key recurrence. Do not switch normal production to `row_seeds`:
   `jax.random.categorical(key, logits[8,V])` is a different random-array contract
   from one key per row or one key for logits[32,V] (sampler.py:682–742).
6. Preserve EOS behavior at the original group granularity. The current decode
   loop stops a whole8-row group when every row is done, while already-finished
   individual rows can continue advancing until their group finishes. At each
   combined step, calculate which original groups were active BEFORE that step.
   Freeze all row leaves and the group's key once that group has finished;
   continue other groups. Do not freeze an individual row earlier than the
   existing implementation. This preserves complete buffer/valid-mask semantics
   as well as trimmed outputs, including a group that ended during first-token
   prefill. Unpack and restore original group-major order before finalization.
7. Reuse the wrapper's existing `Qwen3VLRolloutOutput` assembly and runtime's
   original output order (qwen3vl_vanilla_rollout.py:194–313). Restore temporary
   config/target changes in a finally block. Current2560-row rollouts divide
   evenly into32 or64; use the original8-row path for an incomplete final group
   in other configurations rather than silently padding real training samples.

A new grouped state/decoder is clearer than overloading current `seed.ndim==2`:
that existing case specifically means one key PER ROW, not one per original
8-row group. Explicit pack/unpack functions should document their permutation.
No existing training/checkpoint format needs to change; pending rollout states
are transient and must be fully drained before the actor phase begins.

## Memory estimates from actual model shapes

`ModelConfig.qwen3vl_2b` has28 layers,8 KV heads, head_dim128; cache size3072,
bf16 k/v. Each completion therefore stores
`28 * 2 * 3072 * 8 * 128 * 2 = 352,321,536 bytes = 336 MiB` of KV globally.

| Global decode rows | Rows/chip under FSDP8 | KV GiB/chip, one copy | Extra versus B8 | Two simultaneous KV copies/chip |
|---:|---:|---:|---:|---:|
| 8 | 1 | 0.328125 | 0 | 0.65625 |
| 32 | 4 | 1.3125 | 0.984375 | 2.625 |
| 64 | 8 | 2.625 | 2.296875 | 5.25 |

The last column matters during concatenation while all input microbatch caches
are retained; non-donated JIT input/output states and prefill intermediates can
add further peak memory. `_compiled_decode_fn` currently has no donation policy.
The table is a buffer calculation, not a guarantee of fit. Snapshot12.44 GiB/chip
at B8 includes model/optimizer/other buffers and cannot be extrapolated into a
reliable peak allocation without compiler memory analysis and a live sample.

At B64, token IDs + valid masks + sampled logprobs total only1.6875 MiB globally
(3072*(4+1+4) bytes per row). A single fp32 logits tensor is4.64 MiB/chip at B64.
Full `[B,3072,151936]` logits history, however, would cost13.91 GiB/chip at B64;
keep it disabled. Vision pixels/grids are not part of the decode state and can
be released after their microbatch prefill completes and host metadata is kept.

## Tests and live gates before adoption

- First refactor only: the default8-row composed path must return exactly the
  same prompt tokens, cache, first token/logprob, RNG key and final outputs.
- CPU pack/unpack tests: every row leaf, scalar/static invariants, group-key
  identity, device ownership/permutation, and malformed-state rejection.
- Fixed-logit sampling tests: grouped path versus independent8-row calls over
  many decode steps using production scalar keys. Include all original EOS
  cases, pad-ID generation, group completion and full token/validity buffers.
- Real TPU teacher-forced one-step comparisons from identical prepared states:
  compare baseline8 and grouped32 before stochastic sampling to distinguish
  numeric drift from RNG bugs. Verify all8 devices and expected cache sharding.
- Full same-policy rollout comparison with original images, original8-row
  vision buckets, actual production group keys, and full2048-token decode.
  Require identical prompt/completion tokens and termination plus finite sampled
  logprobs with maximum absolute error<=1e-6. Include different left padding,
  early EOS, multiple groups, and cache capacity boundaries.
- Separate warm timing for image/token preprocessing, each prefill, packing,
  decode alone, and finalization. Compare the same32 or64 rows to independent8
  runs with at least3 paired repeats. Measure end-to-end throughput and valid
  generated tokens/sec, not only higher TensorCore utilization.
- Compiler peak-memory analysis and live HBM snapshots must include retained
  prepared states, packing copies, JIT input/output lifetimes and cached graph
  variants. Do not infer availability from cache bytes alone.
- XProf after warmup must show what changed in QK, AV, dense projections,
  sampling, collectives and host waits. Then verify finite actor updates and a
  durable full-state checkpoint in the same logical training run before keeping
  the optimization. Do not use a separate training replica.
