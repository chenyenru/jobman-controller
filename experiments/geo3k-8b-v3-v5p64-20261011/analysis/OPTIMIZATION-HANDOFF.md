# Optimization handoff: Qwen3-VL-8B Geo3K GRPO v3 on zhuangl-v5p-64 (2026-10-12 ~06:00 UTC)

## Goal and standing instructions
- User priority: **optimize training throughput first**. Running past the TPU's original Sunday 11:59pm PDT window is fine.
- v3 is **PAUSED** (`/home/rebecca/geo3k-8b-v3-v5p64-20261011/PAUSE`, supervisor unit `geo3k-8b-v3-v5p64-20261011-supervisor.service`).
  Do NOT remove PAUSE or restart v3 without the user's explicit go-ahead. The user declined "restart now".
- The 06:45 UTC deadline-stop script was removed at the user's request. Do not re-arm it.
- Never publish anything to Hugging Face. Never copy GCS data across regions. Never read credential files (`.auth/`, `~/.netrc`, `claim*.json`).
- Use Codex only read-only: `codex exec --skip-git-repo-check --sandbox read-only -c model_reasoning_effort=xhigh "..." < /dev/null`.
- Don't commit or push to `/home/rebecca/repo/qwen3vl-tpu` without the user's go-ahead.

## Machines and pitfalls
- **Controller VM** (this host, us-east5) has **15 GB RAM**. Converting the 850 MB xprof trace here OOM-killed the
  Claude session twice. Do heavy trace work on **worker 1** (440 GB RAM; xprof venv at `/home/rebecca/xprof-venv`).
  The localhost-only server wrapper is `analysis/train-prof/xprof_local.py`.
- **TPU:** zhuangl-v5p-64, us-central1-a, 8 hosts x 4 chips (8 TensorCores per host as seen by the profiler).
  JAX rank 0 = physical worker 1. Helpers: `/home/rebecca/geo3k-8b-v3-v5p64-20261011/control.py`
  (`ssh`, `scp_to`, `scp_from`, `parallel`, `idle`, `cloud`). Run them with `/home/rebecca/.venvs/jobman-v4/bin/python`.
- Detach long jobs with `setsid nohup ... &` or `systemd-run --user`. Claude restarts kill plain background jobs.
- Monitor scripts: use `pgrep -f "[x]yz.py"` and make sure the bracket pattern names the CURRENT script. A stale pattern
  made a monitor misread a live run as dead.
- Never call `jax.process_index()` or other JAX APIs before `jax.distributed.initialize()` in harnesses. That crashed with
  "GetSliceInfo can only be invoked after a slice is built".
- For profiling, turn the Python tracer off:
  `o=jax.profiler.ProfileOptions(); o.python_tracer_level=0; o.host_tracer_level=2`.
- Every new process pays about 16 min of XLA compile in training: update 1 takes ~735 s and update 2 ~460 s, vs ~111 s warm.
  The benchmarks compile each bucket in ~3.7 min. JAX 0.9.2 only writes the persistent cache from process 0, so the
  per-rank cache (`QWEN3VL_COMPILATION_CACHE_PER_RANK_ROOT`) is untested and likely not effective.

## Code state
- `source/` = v3 production code. Already merged (protocol sha 55def086..., staged on all workers, never run in the full trainer):
  - index causal mask (`QWEN3VL_CAUSAL_MASK=index`); matches HF exactly with fp32 vision;
  - `QWEN3VL_KV_WRITE=shared_cond`: decode 19.95 -> 12.96 ms/step; rollout 517 -> 390 s per batch, confirmed in the trainer.
  - Pre-change copies are in `analysis/pre-opt-20261011/`.
- `dev-opt2/source/` = source + two changes in `qwen3vl/grpo/runner.py`. Staged and hash-verified on all 8 workers:
  1. `_accumulate_objective`: one jitted loss/aux merge per micro-step, plus the NaN-probe values fetched in one
     `jax.device_get`. Test: `tests/accumulate_objective_test.py` (passes). Warm update 118.6-120.5 s -> 110.9-111.2 s.
  2. `QWEN3VL_MICRO_TIMING=1`: per-host per-micro timestamps written to `$QWEN3VL_MICRO_TIMING_DIR/micro-timing-<proc>.jsonl`.
  - NOT yet merged into `source/` or the protocol.

## Measurements so far (all under analysis/)
- `train-prof/`: xprof of a warm update (`REVIEW-PACKET.md`, `analysis-update3.txt`, `hlo_part.clean.txt`,
  `host_thread_update3.txt`, `codex-review-train-prof.log`); Fable's review is summarized in the session.
  - Gradient program: about 0.78-0.86 s at the 5120 bucket. Matmuls 36%, all-reduce 32% (fsdp weight-grad all-reduce
    caused by `shard(kernel, weight_sharding)` in `model.py` `project()`/Einsum; a custom-VJP reduce-scatter could
    save ~15% of device time).
- `train-bench/`: standalone gradient-step benchmark (`bench_train.py`) and stall reproduction (`bench_stall.py`, `sampler.sh`,
  `correlate.py`, `run*/` logs).
  - Splash decoder attention for training is **63% slower** than XLA (1.34 vs 0.82 s/micro). Keep `decoder_attention: xla`.
  - Peak HBM in a realistic loop is about 40.6 / 95.7 GiB. The earlier "88 GiB" was a benchmark artifact, so memory is
    NOT the blocker for micro-batch 2.
  - `completion_micro_batch_size: 2` is blocked by vision packing: `vision.with_row_owner_axis` needs equal per-row patch
    counts and one window per row. It needs per-row padding with an isolated pad window per row, plus CPU tests.
- `micro-timing/`: real-trainer per-host timing with dev-opt2 (`analyze_timing.py`).
  - All 8 hosts dispatch every micro-step within about 1 ms; there is no late host.
  - About 22% of micro-steps stall an extra ~1.8 s, costing ~38 s per ~111 s update.
- **Root cause of the stalls: Python cyclic GC full collections.** The proof is in `train-bench/bench-train-*.log`
  (GC lines, run with the gc callback).
  - Each host tracks about 3.1M objects; gen-2 collections take 1.43-1.61 s on every host at the same micro-steps.
  - `gc.freeze()` cuts them to 2-13 ms.
  - BUT in the benchmark, total time did not drop (83.2 -> 84.2 s): a new +0.46 s slowdown on about every 5th micro-step
    appeared after freezing. Not GC (all collections < 13 ms). Unexplained.
- `stall-probe/`: model-free all-reduce and local-matmul loops show no periodic stalls, so this is not the system or agents.
- Kernel: no memory, compaction or reclaim pressure and no D-state threads during stalls (`sampler-*.log`).

## Suggested next steps (ordered)
1. Real-trainer timing run (harness `analysis/micro-timing/`: `run.py`, `launch.sh`, `timing_entry.py`; ~30 min) with GC
   control in dev-opt2. Apply `gc.freeze()` after setup (after model, optimizer and rollout engine creation). Optionally
   `gc.disable()` inside each optimizer update, with `gc.collect()` between updates. Baseline: ~111 s per warm update.
   Explain any residual periodic slowdowns, e.g. the +0.46 s pattern; add per-phase timing to the benchmark if needed.
2. Decode early exit: stop the decode loop when every row has emitted a stop token. Every chunk currently runs all 4096
   steps (~57 s). Must keep outputs identical; add a CPU test.
3. Per-row vision padding so `completion_micro_batch_size: 2` works, then benchmark mb2. Per-micro comm and fixed costs
   would halve. HBM headroom looks ample (~40 GiB peak).
4. Reduce-scatter instead of all-reduce for weight gradients (custom VJP on the projection gather).
5. Rollout batch 128 (3 chunks instead of 6): unmeasured; check decode memory.
- After each change: CPU tests, a TPU benchmark or timing run, and outputs or gradients identical to the current code.
  Then merge into `source/`, update `protocol-train.json` hashes and `source_patches`/`performance` entries and
  `protocol-train.sha256`, run `test_preflight.py`, and restage. Restarting v3 needs the user's approval.
