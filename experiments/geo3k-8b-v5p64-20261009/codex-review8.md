No confirmed blocker, but three major findings.

**Confirmed findings**

- **Major — Per-rank directories do not produce per-rank caches.** [runtime.py:116](/home/rebecca/geo3k-8b-v5p64-20261009/source/qwen3vl/grpo/runtime.py:116): JAX 0.9.2’s [_cache_write:803](/home/rebecca/.cache/uv/archive-v0/rnqQUdzFc7i9krln/jax/_src/compiler.py:803) skips every nonzero process, including local rollout compilations. Ranks 1–7 therefore remain cold across restarts. **Fix:** use a version-pinned writer supporting writes from each rank into its isolated directory. Also reject `JAX_SHARE_BINARY_BETWEEN_HOSTS=true`: a warm publishing rank can return from cache while cold peers wait for publication. That flag defaults to false.

- **Major — Sorting can misalign partial micro-batch sizes across hosts.** [runner.py:729](/home/rebecca/geo3k-8b-v5p64-20261009/source/qwen3vl/grpo/runner.py:729): five completions with micro-batch size two are accepted. Independent sorting can produce batch-size schedules `[1,2,2]` and `[2,1,2]`, yielding incompatible global actor shapes and possible collective failure. Reproduced with the actual batching validator. **Fix:** keep the partial tail at a fixed position, sort only among equal-size batches, or require divisibility. Current micro-batch size one avoids this.

- **Major — Oversized-frame failures bypass coordinated validation.** [vision.py:624](/home/rebecca/geo3k-8b-v5p64-20261009/source/qwen3vl/vision.py:624), [runtime.py:702](/home/rebecca/geo3k-8b-v5p64-20261009/source/qwen3vl/grpo/runtime.py:702): `measure_vision_shape()` never calls `compute_grid_data()`. A frame exceeding the window passes synchronized measurement, then raises during one host’s actual encoding; peers can continue toward collective/barrier waits. **Fix:** check maximum frame patches during measurement so the existing sentinel exchange coordinates rejection. The present 1024-window/262144-pixel configuration should avoid this for correctly bounded images.

- **Minor — Sorting exposes an existing order-dependent metric alias.** [runner.py:1028](/home/rebecca/geo3k-8b-v5p64-20261009/source/qwen3vl/grpo/runner.py:1028), [tracking.py:282](/home/rebecca/geo3k-8b-v5p64-20261009/source/qwen3vl/grpo/tracking.py:282): the first `ratio_mean` is unweighted; subsequent values receive `loss_scale`. With equal weights, ratios `[1,2]` produce `2`, reversed produce `2.5`. **Fix:** derive normalized aliases from accumulated sufficient statistics. This affects the finite-check alias; logged W&B ratio statistics use the correct sums/counts.

**Suspected, not reproduced**

- **Major — Windowed rollout now shares the actor’s cached Splash kernel object.** [vision.py:95](/home/rebecca/geo3k-8b-v5p64-20261009/source/qwen3vl/vision.py:95), [vision.py:354](/home/rebecca/geo3k-8b-v5p64-20261009/source/qwen3vl/vision.py:354): both enter with `batched=True`; an actor patch bucket matching `window` reuses the same kernel. Existing comments document transformation-state leakage motivating rollout/actor separation. The supplied vision comparison does not cover subsequent actor gradients. **Fix/verification:** discriminate kernel caching by execution role, or verify windowed prefill followed by actor forward/backward without clearing caches.

**What looks correct**

- For valid cumulative boundaries, real scatter indices are unique. Invalid gathers repeat patch zero but remain in segment 1; scatter index `sequence_length` is dropped, without clipping onto the last patch. Empty windows write nothing. Indices are int32; scaling and returned values preserve Q’s dtype.
- Padding creates exactly `target_windows` windows. Truncating attention within the oversized structural padding window cannot affect real frames. Original patch order and merge-group boundaries remain intact, including deepstack features.
- `PartitionSpec()` with `batch_axis=None` is valid on the local fsdp4 mesh: it requires replicated Q/K/V and output inside Splash. The window count need not divide four.
- Rank-4 actor attention keeps its old dispatch. **Evaluation does change**, because it uses the local sampler. The preprocessing guard also applies to actor and CPU/GPU encoding whenever the environment variable is enabled.
- Sorting preserves logical update membership, advantages, sampled old logps, reference logps, loss normalization, and optimizer cadence. However, it changes sequence—and potentially vision—padding buckets, so numerical differences can extend beyond gradient summation order.
- Cache naming uses the finalized JAX rank correctly. Re-enabling overrides startup `false` **before first compilation**; an already-latched disabled cache needs resetting. Changed lowered computations receive different persistent cache keys, so ordinary source changes do not inherently reuse stale executables.

Review used local source and isolated Python checks only; no files changed or training, network, TPU, or SSH operations ran.