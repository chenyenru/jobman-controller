# JAX compile cache on gs:// — per-step GCS operations (2026-10-18)

Status: analysis + proposal only. No code or run state changed. The run was not live when this was
written (slice deleted 2026-10-17 20:24 UTC, supervisor WAITING_FOR_CAPACITY, durable step 110).

## 1. Source: confirmed

**Monitoring, 1-minute alignment** (`storage.googleapis.com/api/request_count`, bucket `rebecca_east5`,
grouped by method), aligned with the supervisor's phase log (`journalctl --user -u qwen35-grpo-supervisor`, ±70 s):

| window (UTC, 2026-10-17) | phase | List | Meta | Read | Write | Delete |
|---|---|---|---|---|---|---|
| 03:04–03:06 | UPDATE 79 starts 03:05 | 896 | 936 | 80 | 0 | 0 |
| 03:08–03:10 | end of update 79 → step-80 bucket commit | 599 | 622 | 96 | 217 | 210 |
| 03:11–03:17 | ROLLOUT 80 | 0 | 0 | 0 | 0 | 0 |
| 03:18–03:20 | UPDATE 80 starts 03:17 (no commit, odd step) | 896 | 936 | 80 | 0 | 0 |
| 03:22–03:29 | ROLLOUT 81 | 0 | 0 | 0 | 0 | 0 |

Over 15 consecutive updates (steps 79–93, 03:00–06:12): **895 ListObjects, 924 GetObjectMetadata, 80 ReadObject
per update**, all inside the first ~2–3 min of the update process (MaxText load / jit). Rollout minutes are zero.
The bursts happen on steps with and without a bucket commit, so they are not from checkpointing.

**Not checkpoint restore:** in steady state the broker hands `update.py` the host-local tmpfs snapshot
(`state['next_checkpoint']` = `local_path(...)`), so `load_parameters_path` and the orbax restore read local disk.

**Mechanism** (JAX 0.11.0, the pinned version in `runtime/host_setup.sh`):
- `agent.py:31` sets `JAX_COMPILATION_CACHE_DIR=gs://rebecca_east5/qwen35-deepscaler-grpo/jax-cache/trainer` for every
  per-step `update.py` process. `update.py:20` passes it to MaxText as `jax_cache_dir`, and MaxText calls `compilation_cache.set_cache_dir`.
- Each update is a fresh process, so every jit/eager compile (around 120 per host) does a persistent-cache lookup.
  `LRUCache.get` (`jax/_src/lru_cache.py`) calls `cache_path.exists()` on the gs:// epath. A miss is a HEAD (GetObjectMetadata),
  then a prefix list (ListObjects) to check for a "directory". This explains the List ≈ Meta pairing.
- `_cache_write` (`jax/_src/compiler.py`) stores an entry only if the compile took ≥ `jax_persistent_cache_min_compile_time_secs`
  (default 1 s), and only from process 0. Small programs therefore miss again on every step.
- The bucket cache holds only **11 entries (752 MiB)**, the large trainer programs. That gives ~10 hits/host/step
  (≈80 ReadObject / 8 hosts) and ~112 misses/host/step (≈895 List / 8 hosts).

**Not done:** live `JAX_EXPLAIN_CACHE_MISSES` / debug logging on a worker. No worker was up, and enabling it would need a
code/env change. It can be added together with the fix (one step's log would list the missed module names).

## 2. Proposed fix: host-local cache, seeded from the bucket via a manifest

JAX writes only from process 0, and hosts 1–7 get the large programs only through the shared dir. So a plain local dir
would bring back 7-of-8-host recompiles (~7 min vs ~3.5–4 min updates). `jax_share_binary_between_hosts` is unsafe here:
when process 0 hits its own cache, it never publishes to the KV store, and hosts that miss block until the timeout.

Proposal (in `worker/agent.py`, no change to `update.py` semantics):
1. Change `JAX_COMPILATION_CACHE_DIR` to a host-local dir, e.g. `T/'jax-cache/trainer'` (boot disk, persists across steps
   within a placement, re-seeded after replacement).
2. **Sync down**: before launching each `update`, every host GETs `gs://…/jax-cache/trainer/MANIFEST.json`
   (1 Class B op). For each listed entry missing locally, it downloads it by deterministic name. This is a no-op after the
   first step on a placement.
3. **Sync up**: after a successful update on worker 0 only, local `*-cache` files not in the manifest are uploaded
   create-once (`if_generation_match=0`; PreconditionFailed = already there). Then the manifest is rewritten with
   `if_generation_match=<read generation>`. In steady state nothing is new, so there are zero writes.
4. One-time manifest bootstrap from the existing 11 objects (a single listing in `launch.py redeploy`). Without it,
   hosts 1–7 would recompile once on the first step after deploy.

Semantics: same compiled programs and the same numerics. Only the cache location changes. Big programs now load from
local disk instead of ~750 MiB of GCS reads per host per step, so updates should be slightly faster.

Optional, later: `JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0` with the local cache would also cache the ~112 small
programs (each under 1 s of compile) at no per-lookup GCS cost. Enable it only after one step's manifest confirms their keys
are stable across steps; otherwise worker 0 would upload new objects every step.

Rejected cheaper alternative: keep gs:// and only set min_compile_time=0 / min_entry_size=-1. Misses become hits
(HEAD + GET, both Class B), which removes most lists. But it still costs ~2,000 Class B ops/step (~$0.0008/step), adds
GCS latency to every lookup, and writes a new object every step if any small-program key is not stable.

Rollout: run is not live now. When it resumes, apply via `launch.py redeploy` at a bucket-checkpoint boundary
(even step); needs user OK.

## 3. Savings

Per update today: 895 List × $0.005/1k + 924 Meta × $0.0004/1k + 80 Read × $0.0004/1k ≈ **$0.0049/step**.
The observed cadence is ~12.8 min/step (15 updates in 179 min), ≈ 113 steps/day, so ≈ **$0.55/day** while training.
That is ~11% of the $5/day target.

After the fix: 8 manifest GETs/step ≈ $0.000003/step, plus ~88 seed reads per placement. That is ≈ **$0.0004/day**, or about 99.9%
of this component removed. Over the remaining ~889 steps (1000 − 111) it saves ≈ **$4.3**. It also removes ~6 GB/step of
same-region cache reads (no egress charge, but time).

For context, the next-largest recurring item is the bucket commit itself: ~600–680 List + ~620 Meta + ~220 Write + ~210 Delete
per commit (orbax save + `prune_bucket`), every 2 steps, ≈ $0.0045/commit ≈ $0.25/day. That is out of scope here.

## 4. Other experiments

| experiment | cache dir | process lifetime | exposure |
|---|---|---|---|
| Qwen3.5 GSM8K GRPO (`sft-rl-code-qwen35-gsm8k`, `gsm8k-grpo/worker/agent.py:31`) | `gs://rebecca_east5/qwen35-gsm8k-grpo/jax-cache/trainer` (11 obj, 750 MiB) | per-step process | **same pattern, same cost per step**. Run completed (233/233), so no current cost; any re-run of this code inherits it |
| Qwen3.5 GSM8K SFT us-east5 (`gsm8k-cot6144-sft/launch.py:298`) | `gs://rebecca_east5/qwen35-gsm8k-grpo/jax-cache/sft` (9 obj, 401 MiB) | one long-lived MaxText process per placement | lookups only at process start (≈ hundreds of ops once, not per step); COMPLETED |
| Qwen3.5 GSM8K SFT europe-west4 | `gs://rebecca_europe_west4/…/jax-cache/sft` (region-local via `sites` output override) | same | same as above; WAITING_FOR_CAPACITY |
| `qwen35-grpo-resident` branch (untested) | gs:// for **both** `JAX_COMPILATION_CACHE_DIR` and `VLLM_XLA_CACHE_PATH` | resident | inherits the issue for the trainer and adds it for vLLM; fix before first launch |
| Gemma GRPO (`grpo-gsm8k-20260912`) | host-local (`$runtime/jax-cache-*`, MaxText `~/jax_cache`) | — | not affected |
