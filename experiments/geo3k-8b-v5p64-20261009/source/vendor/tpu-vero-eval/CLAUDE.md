# CLAUDE.md

Guidance for Claude Code working in this repository.

## Project Overview

`tpu-vero-eval` is a TPU-focused fork of `lmms-eval`. The only currently
supported workflow is **evaluating Qwen3-VL-8B-Instruct on a multi-host
TPU slice** (verified on v5p-64) via the in-process vLLM-on-TPU backend
from `tpu-inference`.

The SLURM/Della/CUDA launchers from the upstream fork have been removed;
see git history for the original SLURM path if needed. Upstream
`lmms_eval/tasks/` and `lmms_eval/models/` are otherwise untouched.

## Machine / TPU slice (where this runs)

**Claude Code runs *on* TPU host 0** of the slice — not a separate dev box.
So local `Bash` commands execute on the eval host itself; you can read
logs, inspect the venv, and probe `/dev/vfio` directly. Verified
2026-05-29 (`gcloud compute tpus tpu-vm describe`, on-box probes).

| Property | Value |
|---|---|
| GCP project | `vision-mix` (project number `289186856710`) |
| Zone | `us-central1-a` |
| TPU slice name | `zhuangl-v5p-64` (acceleratorType `v5p-64`, runtime `v2-alpha-tpuv5`, state `READY`/`HEALTHY`) |
| Topology | **8 worker hosts (0–7), 4 v5p chips each → 32 chips total** (8 `networkEndpoints` in describe; `ct5p-hightpu-4t` per host) |
| This host | `t1v-n-f4a0c189-w-0` = **worker 0** (internal IP `10.128.0.23`, external `34.58.81.162`) |
| Per host | 208 vCPU, 440 GiB RAM (no swap), Ubuntu 22.04, kernel 5.19, x86_64 |
| Per chip | TPU v5p (~95 GiB HBM/chip); 4 chips exposed as `/dev/vfio/0..3` |
| Root disk | 97 GB (~58 GB free) — small; large artifacts go to the bucket |
| Storage | bucket `linrong-vlm-tpu-us-central1-a` gcsfuse-mounted at `~/bucket` |

**Why TP=4, not 32.** `TP=4` = exactly one host's 4 local chips. The eval
is single-process and runs only on host 0; vLLM tensor-parallel spans the
4 local chips. Workers 1–7 are not used for inference — they exist only
to satisfy JAX `SliceBuilder` quorum (a v5p-64 won't init the TPU backend
single-host). See "Multi-host TPU pitfalls" below.

**Do not run `jax.devices()` single-process on this host** — it blocks on
quorum and dies with `DEADLINE_EXCEEDED: SliceBuilder`. Use
`jax.local_devices()` (returns the 4 local chips) or fan out via
`gcloud alpha compute tpus tpu-vm ssh zhuangl-v5p-64 --zone=us-central1-a --worker=0,1,...,7`.

**Toolchain.** System `python3` is 3.10.12; the eval/RL venv is
`~/.venvs/qwen3vl-grpo-vllm` (Python 3.12.13, `vllm 0.19.1rc1.dev321+g6dc949140`,
`jax 0.9.2`, `torch 2.10.0+cpu`). `uv` at `~/.local/bin/uv`. **No** `gh`,
node, go, rust, or CUDA. Always invoke the venv python by absolute path.

## TPU evaluation (the only path)

```bash
# Smoke
LIMIT=4 bash examples/eval_qwen3vl_tpu.sh

# Full ChartQA test split (~3.5 h)
bash examples/eval_qwen3vl_tpu.sh

# Other domains
PROFILE=stem          bash examples/eval_qwen3vl_tpu.sh
PROFILE=knowledge-rec bash examples/eval_qwen3vl_tpu.sh
PROFILE=spatial-action bash examples/eval_qwen3vl_tpu.sh
PROFILE=csg           bash examples/eval_qwen3vl_tpu.sh
PROFILE=all-zs        bash examples/eval_qwen3vl_tpu.sh
```

Full setup + multi-host gotchas: `docs/TPU_SETUP.md`.

## Files of record (TPU path)

| File | Purpose |
|---|---|
| `lmms_eval/models/simple/vllm_tpu.py` | `vllm_tpu` registered wrapper — passes local TPU device IDs via `additional_config["sharding"]["sharding_strategy"]["device_indexes"]` |
| `examples/eval_qwen3vl_tpu.sh` | Multi-host launcher (host 0 = eval, workers 1-7 = JAX-keep-alive stubs) |
| `examples/build_eval_env_tpu.sh` | Builds `~/.venvs/qwen3vl-grpo-vllm` if missing |
| `set_paths_tpu.sh` | TPU paths convenience |
| `docs/TPU_SETUP.md` | Full setup + safe vmem profile + reproduced ChartQA numbers |

## Safe vmem profile (defaults baked into the launcher)

| Knob | Default | Why |
|---|---|---|
| `MAX_NUM_SEQS` | `16` | **Real vmem knob.** Bounds the concurrent batch → bounds the compiled attention shape. `>=64` triggers `RESOURCE_EXHAUSTED ... Ran out of memory in memory space vmem`. Raise (24→32) to go faster, testing headroom |
| `MAX_NUM_BATCHED_TOKENS` | `16384` | **Floor** — vLLM enforces ≥ per-image MM tokens (16k cap; real ChartQA ≈510 tok). Also caps per-step encoder work |
| `BATCH` | `8` | **Inert** for `vllm_tpu` — `generate_until` submits the whole task in one continuous-batched `.chat()`; `--batch_size` no longer chunks (kept for CLI parity) |
| `TP` | `4` | Local chips per host on v5p |
| `HBM` | `0.85` | Inference-only |

## Speed optimizations (2026-05-29, measured on full ChartQA 2500)

Original full run was ~90–120 min end-to-end (~75 min inference). Measured
full ChartQA 2500 (2026-05-29/30):

| Setting | Wall | relaxed_overall |
|---|---|---|
| Original (host 0, native) | ~90–120 min | 0.842 |
| **`SHARDED=1` (native res) — RECOMMENDED** | **26m 20s** | **0.846** (preserved) |
| `SHARDED=1 IMG_SIZE=512` | 22m 33s | 0.816 (−2.6 pts, downscaling) |

`SHARDED=1` alone preserves accuracy (0.846 ≈ 0.842) and is ~3.5–4.5× faster;
it's inference-bound (native per-resolution vision recompile, ~150 tok/s).
`IMG_SIZE=512` is slightly faster (compile-bound) but downscales high-res
charts → −2.6 pts. Use native `SHARDED=1` for real numbers.

1. **Continuous batching** — `vllm_tpu.generate_until` issues ONE `.chat()`
   for the whole task instead of the inherited `BATCH`-sized micro-batch loop
   (which called `.chat()` ~313×, capped concurrency at 8/16, drained to ~1
   per chunk tail). Correct but secondary — *not* the main bottleneck.
2. **`IMG_SIZE` (the big single-host win)** — the real wall was the
   tpu-inference Qwen3-VL vision encoder being `jax.jit` static on `grid_thw`
   → a fresh multi-second XLA compile per unique image resolution. ChartQA's
   varied native sizes (the wrapper doesn't resize Qwen3-VL: `_is_qwen_vl_model`
   only matches qwen2/2.5-VL) meant a recompile on nearly every image.
   `IMG_SIZE=512` stretches every image to a fixed 512×512 → vision compiles
   ONCE; prefill ~64 → ~420–725 tok/s. **Costs ~2.6 acc pts**
   (`relaxed_overall` 0.842 → **0.816**, human 0.744→0.712, aug 0.940→0.919) —
   it's a speed/accuracy knob; run native (no `IMG_SIZE`) for the canonical
   0.842, or raise to 768/1024 to recover accuracy.
3. **`SHARDED=1` (8-host data parallel, ~8×)** — every host runs an
   independent standalone eval on its 4 local chips
   (`TPU_PROCESS_BOUNDS=1,1,1`, no quorum/mesh) over a disjoint 1/8 stride
   (`LMMS_DP_RANK`/`LMMS_DP_SIZE` in `evaluator.py`, gather gates stay on
   `WORLD_SIZE=1`); launcher scp's code to all hosts first; `tools/merge_shards.py`
   recombines per-sample scores. Mirrors the RL rollout's per-host vLLM + data
   shard. See [[rl-multihost-vllm-pattern]] in memory.

Validate changes with `LIMIT=64`; watch vLLM's `Processed prompts` tok/s.

## Architecture (upstream lmms-eval)

- **Tasks:** `lmms_eval/tasks/{task_name}/*.yaml` — describe dataset / prompt / metric.
  Files like `chartqa_qwen3_zs.yaml` define a single task with name `chartqa_qwen3vl_zs`.
- **Models:** `lmms_eval/models/simple/` (direct backends) + `lmms_eval/models/chat/` (API-style).
  `vllm.py` is the CUDA path (kept for parity but unused here); `vllm_tpu.py` is the TPU subclass.
- **Evaluator:** `lmms_eval/evaluator.py` orchestrates task loading, request batching, metric aggregation.
- **CLI:** `python -m lmms_eval --model vllm_tpu --tasks chartqa_qwen3vl_zs ...`.

## Multi-host TPU pitfalls (see `docs/TPU_SETUP.md` for the full set)

1. **Use device_indexes explicitly.** Without `additional_config["sharding"]["sharding_strategy"]["device_indexes"]`, `tpu_worker.init_device` falls back to `jax.devices()[:N]` (global) and crashes on workers with `MemoryStats is only supported for addressable PjRt devices`. The `TUNIX_VLLM_USE_LOCAL_TPU_DEVICE_IDS=1` env var only triggers tunix's sampler — it doesn't help direct `LLM()` calls.
2. **Workers run JAX-stubs, not vLLM.** Running 8 independent vLLM engines breaks JAX SPMD with `FAILED_PRECONDITION: program continuator halted`. Phase-5 only works because its SPMD trainer drives lockstep — eval has no driver.
3. **JAX quorum still needed.** Single-process JAX init on a v5p-64 fails with `DEADLINE_EXCEEDED: SliceBuilder`. Fan out via `gcloud alpha compute tpus tpu-vm ssh ... --worker=0..7` with `TUNIX_JAX_DISTRIBUTED_AUTO_INIT=1` so workers establish quorum.
4. **`HF_HUB_OFFLINE=1` breaks `load_dataset`.** Host 0 has internet; let it resolve metadata online (parquet is served from the bucket cache).
5. **gcsfuse cache lies.** Tarballs rewritten on host 0 stay stale on workers' gcsfuse for minutes — `gcloud compute scp` directly to workers' local disk when fresh-write matters.

## Environment

Use `~/.venvs/qwen3vl-grpo-vllm` (env #3 from `vlm-tpu/docs/qwen3vl/ENVIRONMENTS.md`),
jax 0.9.2 / vllm 0.19.1rc1.dev321+g6dc949140.tpu / Python 3.12. **Do not
mutate the proven envs** — for new work, clone or build a fresh venv per
`examples/build_eval_env_tpu.sh`.

## Outputs

Results land in `gs://linrong-vlm-tpu-us-central1-a/lmms_eval/<run>/<hostname>/`
(via gcsfuse at `/home/linrong/bucket/`). Each run produces:
- `run.log` — full stdout+stderr
- `<ts>_results.json` — aggregated metrics
- `<ts>_samples_<task>.jsonl` — per-sample (prompt, response, score)

## Reproduced reference: ChartQA test (Qwen3-VL-8B-Instruct, zero-shot, 2026-05-29)

| Metric | Value | ± Stderr |
|---|---|---|
| relaxed_overall | 0.842 | 0.0073 |
| relaxed_human_split | 0.744 | 0.0123 |
| relaxed_augmented_split | 0.940 | 0.0067 |

## Deferred (not yet wired)

- CoT / judge-server tasks (`mmifeval`, `mm_mt_bench`, `mia_bench`, `charxiv*`) —
  need a separate vLLM judge LLM for answer extraction; current launcher
  only does direct-answer.
- Multi-host data partitioning — host 0 runs the full eval; workers idle.
  For a faster sweep we'd shard the dataset across 8 hosts and aggregate.

## Code style (upstream lmms-eval)

- Line length 240 (black), isort with black profile.
- Type hints required for new code; PEP 8 snake_case.
- Public APIs need docstrings; f-strings for formatting.
