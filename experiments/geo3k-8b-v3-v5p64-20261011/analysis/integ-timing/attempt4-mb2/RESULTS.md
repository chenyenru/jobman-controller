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
