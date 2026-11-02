# Decode QK prefix candidate — unintegrated

`attention_prefix.py` is disabled (`FAST_PATH=False`) and no existing source,
launch script, running process, deployment, or scheduler was changed.

## Evidence and choice

The saved `profiles/europe-kv-20260907/summary.json` attributes 32.5969% of device
self time to QK and 27.8022% to AV, with eight active cores. These are the first
bottlenecks after the accepted contiguous KV-cache update. The source recipe
`geo3k-profile-source/config/grpo/geo3k-2b-train.yaml` uses a 1024-token prompt,
2048-token generation limit, and fixed cache length 3072. Model.py initializes
28 layers with 16 query heads, 8 KV heads, and head width 128. Runtime.py creates
an FSDP8/TP1 rollout mesh, leaving one completion per device at global batch 8.

`Attention.attend_projected` (model.py:815–862) uses dense JAX DPA for single-token
decode even when Splash handles prefill. `Qwen3VL.__call__` (model.py:1281–1305)
constructs a full-cache mask from each row's cursor plus its token-valid mask.
Thus decode currently contracts against future keys even though masking then
removes those logits. A grouped-GQA rewrite alone is not clearly beneficial:
JAX already groups query heads through vmap, without explicitly repeating K/V.

The candidate computes QK using only a statically sized prefix that contains
all valid keys: 1536, 2048, 2560, or full 3072. It pads scores back to full 3072
BEFORE the original scale, boolean mask, fp32 softmax and bf16 probability cast.
AV uses the original complete value cache and full 3072 reduction. This avoids
changing softmax or AV reduction lengths or online-softmax rounding. Query/key
are bf16, matching the model's projection, head-norm, and final RoPE cast.
Float32 stays on the original oracle because a small-shape CPU case showed
rounding differences up to 2.3841858e-7.

The common prefix is selected from the actual complete boolean mask, covering
ragged row cursors and arbitrary holes/left padding. Any entirely masked row,
or a valid key at the final position, selects full-cache QK. There are no raw
cursor slice indices. Masked nonfinite keys and values retain oracle behavior;
in particular, the full AV still propagates a masked NaN value as the oracle
does. Unmasked calls, prefill, and other unsupported shapes/dtypes use JAX DPA.

Both JAX 0.9.2 private core/grouping source hashes are checked before enabling
the candidate. The Apache-2.0 copyright/license notice is retained. Primary
source: https://github.com/jax-ml/jax/blob/jax-v0.9.2/jax/_src/nn/functions.py

Upstream TPU paged attention is not a direct replacement: its interface accepts
sequence lengths but does not accept this arbitrary per-token validity mask;
its online softmax/AV path also changes the current bf16 probability rounding.
Source: https://github.com/jax-ml/jax/blob/jax-v0.9.2/jax/experimental/pallas/ops/tpu/paged_attention/paged_attention_kernel.py

## Local validation completed

Isolated CPU interpreter: `/tmp/geo3k-attention-cpu/bin/python` (JAX/JAXlib 0.9.2).
No TPU allocation, checkpoint read, or remote mutation was performed.

- Exact forward outputs for bf16 GQA ratios 1, 2, and 4; all prefix boundaries,
  ragged cursors, holes, left padding, all-masked rows, and a valid final key.
- Exact forward outputs at deployed dimensions B=1 and B=2, T=1, N=16, K=8,
  H=128, S=3072, at last-valid indices 1024/1535/1536/2047/2048/2559/2560/3071.
- Exact float32 forward equality through the explicit oracle fallback.
- Exact bf16 Q/K/V gradient equality for the small ragged-mask case.
- Nonfinite key/value behavior, disabled mode, and prefill fallback.

The six-test suite initially passed five tests; the sixth showed matching bf16
NaNs in both arrays, which NumPy's assertion did not recognize as equal. Only
that assertion was changed to losslessly cast bf16 to float32; its targeted
rerun passed (8.394 seconds). The other five checks had passed in the same
80.899-second suite run. The numerical gate was not relaxed.

CPU HLO inspection at production dimensions shows QK branch contractions with
S=1536/2048/2560/3072, one conditional, and a single unchanged full-length AV
contraction. Unoptimized attention HLO grows from 4,032 to 10,854 bytes. This
is structural evidence, not a TPU runtime or compilation measurement.

## Required next gates

1. At a verified safe recovery point, preserve the full-state training checkpoint
   and test within the same restored logical run, using the accepted KV update
   in both baseline and candidate. Do not launch an independent training replica.
2. Validate numeric intermediates and same-policy sampling on the real TPU,
   including fixed row seeds, images, prompt tokens, valid-token masks, tokens,
   termination and finite log-probabilities. Require exact token equality and
   max absolute sampled log-probability error <=1e-6 before promotion.
3. Check full 2048-token cases crossing every prefix boundary, left padding,
   differing lengths/early EOS, and full-cache fallback. A 128-token microbenchmark
   alone is insufficient because it only exercises the shortest prefix.
4. Warm compilation, measure at least three paired full-length samples, and
   require a meaningful measured speedup (the existing >5% promotion rule is
   reasonable). Record compile time and peak memory separately.
5. Capture XProf after warmup; confirm QK time drops and conditional/collective
   overhead does not erase it. The global mask-bound reduction may introduce a
   scalar FSDP collective; four QK branches enlarge each of 28 layer executables.
6. Keep actor/training sequence attention on its existing path; validate finite
   optimizer updates and a verified durable full-state checkpoint after adoption.

For a full 2048-token generation starting at cache position 1024, these four
buckets reduce QK's average key length from 3072 to approximately 2304 (25%).
Combining that arithmetic reduction with the saved 32.6% QK self-time fraction
suggests an idealized ceiling around 8.2% total decode time reduction before
branch overhead. A short 128-token sample would appear more favorable because
it only uses the half-size prefix. Neither figure is a measured speedup or a
claim of full TensorCore utilization.
