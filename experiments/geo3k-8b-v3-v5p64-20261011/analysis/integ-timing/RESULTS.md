# Combined real-trainer timing (2026-10-12 08:28-08:59 UTC, dev-opt3, runner c8ef57b41f1c, sampler 8fa7998941f0)

Flags: QWEN3VL_GC=update, QWEN3VL_GRAD_SHARDING=param, QWEN3VL_DECODE_GROUP=2, QWEN3VL_ACTOR_VISION_MIN_PATCHES=1024,
training.completion_micro_batch_size=2 (per-row vision padding, length-paired rows), + existing v3 flags. No W&B/ckpt/eval.
2 rollout steps, 8 optimizer updates, all 8 hosts, no errors.

| | today's start (source/) | dev-opt2 (jitted bookkeeping) | + GC control | combined (this run) |
|---|---|---|---|---|
| warm update | 118.6-120.5 s | 110.9-111.2 s | 72.3-77.8 s | 49.0-55.2 s (median 52.9) |
| warm rollout (slowest host) | ~390 s | ~390 s | 347 s | 302 s (hosts 242-302 s) |
| compile updates | 735 + 460 s | 723 + 457 s | 680 + 420 s | 693 s + none (1 vision bucket) |
| est. rollout step | ~860 s | ~835 s | ~643 s | ~525 s |

- Grouped decode: pairs of 64-row chunks 73-108 s (was 2 x 57.15 = 114.3 s); one merge per pair on every host.
  The slowest host gates the step, so the rollout gain (-13% vs 347 s) is below the per-pair mean gain (-25..-30%).
- mb2: 48 micro-steps per update, micro period median ~1.04-1.30 s; padding efficiency unchanged (0.546 vs 0.548 mb1);
  every micro used vision bucket (1024,2,1024) -> no extra compiles.
- Memory: HBM in use before rollout 14.2 GiB (step 1) / 20.1 GiB (steps 2-3); peak 64.9 GiB of 95.7.
  Attempt 3 (attempt3/) OOMed in the step-2 grouped prefill: cyclic garbage holding device buffers accumulated with GC off
  and the last gradient tree stayed referenced. Fixed: logical_grads = None after apply + gc.collect() after the updates
  (2.3 s step 1, 0.2-0.35 s later). Attempts 1-2 OOMed in the survivor merge (whole-tree gather across the 4 batch-sharded
  chips needs ~68 GB); fixed by a per-array merge with pinned output sharding.
- GC: freeze before updates 0.3-2.7 s per rollout step; RSS ~31 GiB.

## Merge candidate at micro-batch 1 (attempt5-mb1-candidate/, 09:29-10:02 UTC)
Flags: QWEN3VL_GC=update, QWEN3VL_GRAD_SHARDING=param, QWEN3VL_DECODE_GROUP=2, QWEN3VL_ACTOR_VISION_MIN_PATCHES=1024, mb1.
- Warm updates 63.5, 67.0, 65.5, 69.8, 67.0, 65.5, 70.0 s (median ~66.5; GC-only 74 s; start of day 111-120 s).
- One compile update (699.7 s); no other compiles.
- Rollout: step 1 313-352 s (incl. compile); step 2 245-315 s across hosts (slowest gates).
- HBM before rollout 19.7 GiB; peak 65.4 GiB. No errors on any host.
- Estimated rollout step ~590 s vs ~860 s at the start of the day (-31%).
(The table above with mb2 is attempt4-mb2/: mb2 is blocked by the bf16 precision defect, analysis/mb2-check/RESULTS.md.)

## mb2 + QWEN3VL_LOGITS_F32=1 (attempt6-mb2-f32/, 10:29-11:07 UTC)
Flags: merge-candidate set + completion_micro_batch_size=2 + QWEN3VL_LOGITS_F32=1. No errors on any host.
- Warm updates 51.6, 54.3, 53.0, 56.4, 52.9, 52.9, 54.3 s (median ~53.6; mb2 with bf16 logits ~52.9; mb1 ~66.5).
- Rollout step 2: 244-314 s across hosts. HBM before rollout 20.1 GiB, peak 66.1 GiB.
- Estimated rollout step ~535 s (mb1 candidate ~590 s, start of day ~860 s). Pending the Stage-1 correctness gate.

## Full candidate (attempt7-full-candidate/, 2026-10-12 19:56-20:27 UTC; runner 19df8050b699 = 6bd23eb)
Flags: QWEN3VL_GC=update GRAD_SHARDING=param DECODE_GROUP=2 ACTOR_VISION_MIN_PATCHES=1024 LOGITS_F32=1 DEBUG_NONFINITE=0,
completion_micro_batch_size=2 (+ VISION_WINDOW_MAX=1024 SORT_MICRO_BY_LENGTH=1 KV_WRITE=shared_cond CAUSAL_MASK=index).
- No errors on any host; all 8 updates finite (per-micro probe off; per-update gate on).
- Warm updates 47.9, 50.5, 49.4, 52.1, 49.6, 49.5, 50.7 s (median ~49.6) -> training phase ~200 s per rollout step.
- One compile update (666 s). Rollout step 2: 241-313 s across hosts (slowest gates).
- Estimated rollout step ~530 s (start of day ~860 s, -38%).
- HBM before rollout 20.0-20.1 GiB; run peak 79.8 GiB of 95.7 (higher than attempt 6's 66 GiB).
- update_check ratios: mean 0.999983-1.000012; per-update min 0.026-0.243, max 1.97-7.00 (mb1/bf16-logits sync-off run:
  min 0.017-0.28, max 2.5-7.4).
