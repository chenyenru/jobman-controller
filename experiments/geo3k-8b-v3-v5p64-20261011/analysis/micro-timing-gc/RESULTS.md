# GC-controlled real-trainer timing (2026-10-12 06:03-06:47 UTC)

Code: dev-opt2/source (runner sha c71a63ca9b2d) = source + jitted bookkeeping + QWEN3VL_MICRO_TIMING + QWEN3VL_GC=update.
Harness: run.py / launch.sh / gc_timing_entry.py (no W&B, no checkpoints, no held-out eval); 2 rollout steps, 8 updates.
QWEN3VL_GC=update: before each rollout step's updates, gc.unfreeze(); gc.collect(); gc.freeze(); gc.disable(); gc.enable() after.

| update | wall (median over hosts) | note |
|---|---|---|
| 1 | 680.3 s | compile (was 722.8 s) |
| 2 | 420.3 s | compile (was 457.2 s) |
| 3-7 | 73.7, 72.3, 77.8, 74.3, 74.1 s | warm; baseline dev-opt2 without GC control 110.9-111.2 s (analysis/micro-timing) |
| 8 | 194.7 s | one micro (82) spent 110 s dispatching = first compile of seq bucket 3072 x vision bucket (512,2,512) |

- Warm update -33% (111 -> ~74 s). No micro-step stalls in updates 3-7: micro period median 0.82-0.86 s, mean 0.75-0.81 s.
- The once-per-rollout collect+freeze costs 0.33 s (step 1, 0.77M objects) / 2.42 s (step 2, 3.72M objects, after compile).
- RSS 28.9 GiB (step 1) -> 50.5 GiB stable during step 2 with automatic GC off.
- Rollout unchanged: chunks 57.1 s, warm rollout 347 s (step 1 391 s incl. compile).
- Residual one-time compiles: each new (sequence bucket x vision bucket) pair compiles once per process (~110 s). Geo3K images
  are <= 512x512 = 1024 patches; 7/384 rows use the 512-patch bucket. Forcing a single 1024-patch vision bucket would remove
  up to 4 such compiles per process at negligible cost (to do).
- Mechanism of the earlier +0.47 s post-freeze slowdowns: gen-2 collections (2-13 ms) landing 30-85 ms into a micro-step;
  JAX registers gc.callbacks hook _xla_gc_callback -> collect_garbage() (jax/_src/lib/__init__.py:123). Probe in mb2-bench.
