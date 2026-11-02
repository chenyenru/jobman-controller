# Rollout profiling — Qwen3-VL-8B Geo3K, zhuangl-v5p-64 (2026-10-09)

Tool: `profile_rollout.py` (trainer's own rollout code, real Geo3K training prompts, 5 generations each,
temperature 1.0, cache 5120, max 1,024 new tokens). Rank 0 = physical worker 1. Traces:
`profile/xprof-{tp4,fsdp4}-b64/` on worker 1 (1.3 GB each, not copied off the TPU).

## Layouts
- `tp1` — `rollout.fsdp: false` → `make_local_rollout_mesh` uses **only `jax.local_devices()[0]`**: one chip per
  host; 3 of 4 chips idle during rollout. Origin: Linrong's commit 81d9af2 (2026-05-22) — with the hidden dim
  sharded over `tp`, vision-embedding injection (`h.at[pos].set`) silently wrote to wrong positions on TPU →
  image-blind rollouts. This is what the stopped run used.
- `fsdp4` — `rollout.fsdp: true` (documented production alternative; hidden dim not tp-sharded).
- `tp4` — `make_local_tensor_parallel_mesh` (diagnostic only today; correctness vs the old bug unverified).

## Measured (warm chunk, wall clock, includes prefill + host work)
| layout | batch | chunk s | ms/step (wall/1024) | tokens/s per host | peak HBM chip0 / others (GiB) |
|---|---|---|---|---|---|
| tp1 | 16 | 24.4 | 23.8 | 465 | — |
| tp1 | 64 | — | — | — | compile OOM: 143.9 G needed (82 G program) |
| fsdp4 | 16 | 10.97 | 10.7 | **974** | 53.7 / 28.4 (cumulative peak) |
| fsdp4 | 64 | 56.75 | 55.4 | 777 | 53.7 / 28.4 |
| tp4 | 16 | 16.9 | 16.5 | 587 | 16.6 / 11.0 |
| tp4 | 64 | 80.06 | 78.2 | 570 | 53.7 / 28.4 |

## Trace breakdown, batch 64 (TPU:0 device time)
| | fsdp4 | tp4 |
|---|---|---|
| prefill module | 35.5 s (vision `splash_mha_fwd_segmented` ×27 layers ≈ 1.24 s each = 33.5 s) | 36.4 s |
| decode module (1,024 steps) | **6.2 s ≈ 6 ms/step** | **4.2 s ≈ 4 ms/step** | (superseded: truncated trace, see "Decode-gap analysis" below)
| wall − TPU time (host-side) | ~15 s | ~39 s |

## Findings
1. One chip per host during rollout (tp1) — fsdp4 alone is ~2.1× faster at batch 16 with no code change.
2. **Vision attention is quadratic in the number of images per chunk**: all images' patches form one sequence
   (64 × 1,024 = 65,536) and the segmented Splash kernel spends ~1.24 s per layer — it does not skip the
   off-image blocks. ~2 s at 16 images, ~34–36 s at 64. Per-image attention (each image ≤1,024 patches) would
   make it linear (est. well under 1 s at 64 images). Also explains the tp1 b64 compile OOM.
3. **Decode itself is fast once batched**: 4–6 ms/step at batch 64 (≈10–16k tokens/s per host if alone).
4. **Large non-TPU time per chunk** (15–40 s at batch 64): host-side work (image preprocessing/tokenization for
   every completion — each prompt's image is processed 5× for its 5 generations — vision-shape exchange,
   detokenization). Needs stage timings (sampler logs were not enabled in the profiler) to split precisely.
5. Correctness: greedy tp4 vs fsdp4 on 128 answers: 18 identical, median common prefix 237 chars — consistent
   with bf16 layout noise (2048-vs-4096 runs diverged at a median 374 chars), not conclusive about the old
   injection bug. tp1 greedy set not saved (run ended at tp1 b64).

## Implication for the 8B run (estimates, to be measured)
Stopped run: ~29 min/rollout batch (tp1, b16, 20 chunks/host). Same settings on fsdp4: ~2× faster.
With per-image vision attention + once-per-prompt image/prompt processing + batch 64 (5 chunks/host):
decode ≈ 5 × up to 4,096 × ~6 ms ≈ ≤2 min plus prefill/host work — plausibly several × faster again.

## Paged decode A/B (2026-10-10, bench_paged.py, production rollout settings, batch 64, 4,096 new tokens)
| variant | decode ms/step (warm, median of 8 hosts) | chunk s | peak HBM GiB |
|---|---|---|---|
| dense (production) | 19.96 | 84.8 | 52.3 |
| paged8 (JAX Pallas paged_attention, 8 pages/block) | 93.10 | 383.7 | 52.3 |
| paged8-kv (+ megacore kv_head) | 88.53 | 365.0 | 52.3 |
| paged4-kv | 90.28 | 372.2 | 52.3 |

Greedy 512 tokens, 128 prompts vs dense: 9/128 identical, median common prefix 79.5 tokens (bf16 noise level,
cf. tp4 vs fsdp4), mean |dlogprob| 0.009 on the common prefix. Verdict: paged decode is ~4.5x slower; not used.
Unexplained: production decode wall ~20 ms/step vs ~6 ms TPU-busy in the xprof trace (not addressed by paged attention).
Logs: profile/paged-bench/logs-run1 (dense), logs-run3 (paged); greedy outputs profile/paged-bench/greedy-*.json.

## Decode-gap analysis (2026-10-11, existing fsdp4 batch-64 trace; scripts decode_gap.py, decode_timeline.py, decode_hlo_stats.py, decode_cats.py)
**Correction:** the earlier "decode module 6.2 s = ~6 ms/step vs ~20 ms wall" gap is a trace artifact. The device trace buffer filled after
~312 of 1,024 decode steps in the raw profile (306x in the subsampled Chrome export; nothing is recorded on any device after t=42.9 s while the host keeps waiting in
_block_until_ready until 57.0 s). 6,195 ms / ~312 steps = 19.9 ms/step of real device time, matching production (decode_done-prefill_done =
82 s / 4,096 steps). There is no idle gap; decode is ~20 ms/step on the TPU. xprof labels 94% of the time HBM-bound (roofline label; ~7.5 ms of it is latency-bound tiny ops).

xprof hlo_stats for jit__decode_fn (8 TensorCores x ~312 recorded steps; per step per core):
| component | ms/step | ops/step | what |
|---|---|---|---|
| KV-cache write + its index math | ~7.5 | ~6,900 | model.py dense path: jax.vmap(dynamic_update_slice) with per-row end_index lowers to a while loop over the 16 local rows for each K and V of each layer (72 loops x 16 = 1,151 iterations/step); each iteration runs tiny ops: DUS on bf16[16,5120,8,128] (2.67 ms total), pred/s32 index fusions (3.55 ms), slices (1.33 ms) -- latency-bound |
| attention over the full 5,120-slot cache | 5.4 | 72 | QK^T and PV fusions read bf16[16,5120,8,128] per layer at ~1.0-1.1 TB/s (~40% of v5p HBM peak) |
| all-reduces | 3.8 | 148 | activations are full-batch [64,...] per chip with D-sharded weights: per-layer MLP bf16[64,12288] (2.17), attention [64,8,128] (0.77), norms f32[64] (0.48), logits bf16[64,151936] (0.34) |
| weight matmuls | ~1.6 | ~250 | MLP/QKV/O/LM-head fusions |
| other | ~1.5 | | (total 19.85) copies, data formatting, all-gather |

Implications: (1) one dynamic_update_slice at the shared scalar cursor per K/V per layer (all rows share end_index in this sampler; NOT a scatter --
vmap already produces a 16-index scatter that XLA expands into the row loop) should remove most of ~7.5 ms/step (upper bound ~-37%, to benchmark); (2) attention cost is proportional to
the 5,120-slot cache regardless of the actual length (paged attention was 4.5x slower; a blocked dense attention bounded by the current
max length is an alternative); (3) all-reduce volume comes from mixing a batch-sharded cache with full-batch activations.

### Review corrections (Codex + Fable, 2026-10-11; codex-decode-review.log)
- No-idle evidence: hlo_stats decode self time / 8 cores = 6,194 ms = recorded decode-module duration, so the cores were busy for the whole
  recorded window; the 243 ms "busy" from the Chrome JSON is an export-subsampling artifact (85,743 ops vs ~2.85 M per core in hlo_stats).
  Host wait 20,320 ms / 19.85 ms = 1,024 steps. The capture is incomplete; buffer exhaustion is the likely but unproven cause.
- Cache-write loop: expected 36 x 2 x 16 = 1,152 iterations/step (1,151 measured average); shapes s32[16,4] (index matrix), s32[1]/s32[3]
  slices, pred[] bounds check and DUS on bf16[16,5120,8,128] match vmap(DUS) -> 16-index scatter -> XLA scatter expander while loop.
  Cursor equality verified in sampler/model (init zeros, one padded prefill, +1 for every row incl. finished rows; no chunked prefill).
  Safest fix: lax.cond(all(end_index == end_index[0]), single scalar-cursor DUS, existing path); apply to the prefill write too.
- Attention bandwidth: 1.0-1.1 TB/s is per TensorCore (and the column is total memory BW); per chip K+V reads are ~2.2 TB/s, ~80% of the
  2.765 TB/s HBM peak -- attention is near roofline, only fewer bytes help. (Earlier "~40% of peak" was wrong.)
- All-reduces: cause is the mesh-free dense decode jit (sampler nullcontext), so shard() is a no-op and XLA follows the stored FSDP
  (D-sharded) weight shardings: 72 matmul partial-sum reductions (MLP gate/up F=12,288; K/V projections), 73 RMSNorm statistic reductions
  over the D-sharded residual stream, 1 logits; plus 36 all-gathers (0.39 ms). Batch-split with replicated weights would read ~16.4 GB per
  chip per step (~6 ms) vs 3.8 + 1.6 ms now -- likely a loss at batch 64.
- A 4,096-token limit means at most 4,095 decode iterations (prefill samples the first token).
