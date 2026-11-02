# tpu-vero-eval — fast Qwen3-VL evaluation on TPU

Evaluate **Qwen3-VL-8B-Instruct** on a multi-host Google **TPU** slice, using
the in-process **vLLM-on-TPU** backend (`tpu-inference`'s JAX backend). A
TPU-focused fork of [`lmms-eval`](https://github.com/EvolvingLMMs-Lab/lmms-eval).

A full **ChartQA** run (2500 examples) goes from **~1.5–2 h → ~26 min** by
fanning the data across all 8 hosts of the slice — **with no loss of accuracy**
(`relaxed_overall` 0.846 ≈ the 0.842 reference).

---

## TL;DR

From **host 0** of a ready TPU slice, with the venv + model already in place:

```bash
cd ~/repo/tpu-vero-eval
LIMIT=16 TASKS=chartqa_qwen3vl_zs SHARDED=1 bash examples/eval_qwen3vl_tpu.sh   # smoke: 2 examples/host (~7 min, mostly compile)
TASKS=chartqa_qwen3vl_zs SHARDED=1 bash examples/eval_qwen3vl_tpu.sh            # full ChartQA, all 8 hosts (~26 min)
```

The combined metrics print at the end and land in
`merged_results.json` under the run directory. That's it.

> **`SHARDED=1`** = use all 8 hosts in parallel (recommended).
> Drop it to run on host 0 only (slower; workers just idle).

---

## Prerequisites

Run these on **host 0** to confirm you're ready (all should succeed):

```bash
hostname                                            # should end in -w-0
ls ~/.venvs/qwen3vl-grpo-vllm/bin/python            # the eval venv (see Setup if missing)
ls ~/bucket/models/Qwen3-VL-8B-Instruct             # model weights (gcsfuse-mounted bucket)
ls ~/repo/tpu-vero-eval                             # this repo
gcloud compute tpus tpu-vm list 2>/dev/null | head  # gcloud auth + TPU access
```

Assumptions (override via env vars — see [Another TPU slice](#running-on-another-tpu-slice)):

- You are on **host 0** of the slice; the launcher SSH-fans out to the other hosts.
- A GCS bucket is **gcsfuse-mounted at `~/bucket`** (model weights + HF dataset cache + outputs live there).
- For `SHARDED=1`: the repo (`~/repo/tpu-vero-eval`) **and** the venv exist on **every** host, and all hosts have outbound internet.

## Setup (one-time)

The launcher defaults to the venv **`~/.venvs/qwen3vl-grpo-vllm`** (the proven
unified vLLM-on-TPU env). If you don't have it, build a parallel eval venv:

```bash
cd ~/repo/tpu-vero-eval
bash examples/build_eval_env_tpu.sh                 # creates ~/.venvs/qwen3vl-eval
# then point the launcher at it:
export VENV_PYTHON=~/.venvs/qwen3vl-eval/bin/python
```

Datasets/weights are read offline from the HF cache in the bucket
(`~/bucket/hf_cache`); the 37 staged lmms-eval datasets + the model are already
there. Full setup + data-staging details: **[`docs/TPU_SETUP.md`](docs/TPU_SETUP.md)**.

## Run an eval

```bash
# Single task, all 8 hosts (recommended), native resolution → preserves 0.842:
TASKS=chartqa_qwen3vl_zs SHARDED=1 bash examples/eval_qwen3vl_tpu.sh

# A whole domain PROFILE (multiple tasks). Default profile is chart-ocr (5 tasks):
PROFILE=chart-ocr      SHARDED=1 bash examples/eval_qwen3vl_tpu.sh   # chartqa(+pro), chartmuseum, evochart, infovqa
PROFILE=stem           SHARDED=1 bash examples/eval_qwen3vl_tpu.sh   # mmmu_pro*, mathvision, mathvista
PROFILE=knowledge-rec  SHARDED=1 bash examples/eval_qwen3vl_tpu.sh
PROFILE=spatial-action SHARDED=1 bash examples/eval_qwen3vl_tpu.sh
PROFILE=csg            SHARDED=1 bash examples/eval_qwen3vl_tpu.sh
PROFILE=all-zs         SHARDED=1 bash examples/eval_qwen3vl_tpu.sh   # union of all five

# Smoke any of the above with LIMIT=N (caps examples per task; use N >= NUM_HOSTS):
LIMIT=16 TASKS=chartqa_qwen3vl_zs SHARDED=1 bash examples/eval_qwen3vl_tpu.sh
```

`TASKS=a,b,c` overrides `PROFILE`. Task names are the YAMLs under
`lmms_eval/tasks/*/` (e.g. `chartqa_qwen3vl_zs`).

## Output — what you get

Per run, under `~/bucket/lmms_eval/<RUN_NAME>/`:

| File | What |
|---|---|
| `merged_results.json` | **combined metrics across all 8 shards** (SHARDED runs) — start here |
| `<host>/run.log` | full stdout/stderr per host (tail this live) |
| `<host>/<ts>_results.json` | that host's shard metrics |
| `<host>/<ts>_samples_<task>.jsonl` | per-example: prompt, model answer, target, score |

The launcher also prints the merged metric table at the end. To re-merge by hand:

```bash
~/.venvs/qwen3vl-grpo-vllm/bin/python tools/merge_shards.py ~/bucket/lmms_eval/<RUN_NAME>
```

## Knobs (cheat sheet)

All optional; sensible defaults baked in.

| Env | Default | What it does |
|---|---|---|
| `SHARDED` | `0` | `1` = all 8 hosts eval disjoint shards in parallel (~4–5× faster). |
| `TASKS` | — | Comma-separated task list; overrides `PROFILE`. |
| `PROFILE` | `chart-ocr` | Named task group (see [Run an eval](#run-an-eval)). |
| `LIMIT` | — | Cap examples per task (smoke). Global cap, sharded across hosts. |
| `IMG_SIZE` | — | Fixed SxS image resize → vision encoder compiles once (faster), **at an accuracy cost on high-res images** (see [Speed](#speed--accuracy)). Unset = native res. |
| `RUN_NAME` | auto | Output dir name. |
| `MODEL_PATH` | bucket path | Point at another checkpoint. |
| `MAX_NUM_SEQS` | `16` | Concurrency / TPU vmem knob; raising risks `vmem` OOM. |
| `VENV_PYTHON`, `TPU_NAME`, `ZONE`, `NUM_HOSTS` | slice defaults | See [Another TPU slice](#running-on-another-tpu-slice). |

Full knob table: [`docs/TPU_SETUP.md`](docs/TPU_SETUP.md).

## Speed & accuracy

Measured on full ChartQA test (2500, zero-shot, 2026-05-29/30):

| Setting | Wall (end-to-end) | `relaxed_overall` | human / aug |
|---|---|---|---|
| Original (host 0 only, native res) | ~90–120 min | 0.842 | 0.744 / 0.940 |
| **`SHARDED=1` (native res) — recommended** | **26m 20s** | **0.846** (preserved) | 0.751 / 0.940 |
| `SHARDED=1 IMG_SIZE=512` (fastest) | 22m 33s | 0.816 (−2.6 pts) | 0.712 / 0.919 |

Two independent levers:

- **`SHARDED=1` (use it).** Every host runs an independent eval on its own 4
  chips (isolated to a single-host slice via `TPU_PROCESS_BOUNDS=1,1,1`, no
  shared mesh) over a disjoint 1/N data stride; `tools/merge_shards.py`
  recombines the per-sample scores. Mirrors how the RL rollout uses vLLM across
  the slice. No accuracy effect.
- **`IMG_SIZE` (optional, accuracy trade-off).** The TPU vision encoder is
  `jax.jit`-compiled *per unique image resolution*, so ChartQA's varied native
  sizes recompile on nearly every image — the dominant single-host cost.
  `IMG_SIZE=512` stretches every image to 512×512 so it compiles **once**
  (prefill ~64 → ~420–725 tok/s). But it **downscales** high-res charts: a
  per-doc diff shows ≤512px images are unaffected while >1M-px images lose
  ~10 pts (digit/label misreads). So: run **native for real numbers**; use
  `512` for fast approximate sweeps; or set `IMG_SIZE` *bigger than your images*
  (`768`/`1024`) to keep the single-compile speedup with little accuracy loss.

Note: with `SHARDED=1`, 8 hosts compile at once and contend on the shared
`JAX_COMPILATION_CACHE_DIR` — the first run is compile-heavy; a warm cache (or a
per-host cache dir) shrinks it.

## Running on another TPU slice

Everything machine-specific is an env override (defaults target a `v5p-64`):

```bash
TPU_NAME=my-slice ZONE=us-central1-a NUM_HOSTS=8 \
MODEL_PATH=/path/to/Qwen3-VL-8B-Instruct \
VENV_PYTHON=$HOME/.venvs/qwen3vl-eval/bin/python \
EVAL_REPO_ROOT=$HOME/repo/tpu-vero-eval \
BUCKET_OUTPUT=$HOME/bucket/lmms_eval/myrun \
JAX_COMPILATION_CACHE_DIR=gs://my-bucket/jax_caches/qwen3vl_eval \
TASKS=chartqa_qwen3vl_zs SHARDED=1 bash examples/eval_qwen3vl_tpu.sh
```

| Env | Default | Meaning |
|---|---|---|
| `NUM_HOSTS` | `8` | Worker hosts in the slice (sets the ssh fan-out + `LMMS_DP_SIZE`). |
| `TP` | `4` | Tensor-parallel = local chips per host. |
| `CHIPS_PER_PROCESS_BOUNDS` | `2,2,1` | 3D local-chip bounds for the per-host standalone init; must multiply to `TP`. |

Requirements: the repo (`EVAL_REPO_ROOT`) and venv (`VENV_PYTHON`) must exist on
**every** host; hostnames must carry a `-w-N` suffix (`N` = shard rank); all
hosts need outbound internet for the small `load_dataset` metadata call. The
launcher scp's the current `lmms_eval`/`tools` to every host before fan-out so
they run identical code.

## How it works (mental model)

A TPU `v5p-64` slice is **8 host VMs × 4 chips = 32 chips** wired as one fabric.
A single host can't init the TPU backend alone (it waits for the others —
`DEADLINE_EXCEEDED: SliceBuilder`). Two ways this repo uses the slice:

- **Legacy (default, `SHARDED=0`):** host 0 runs the whole eval on its 4 chips
  (`TP=4`); workers 1–7 run a tiny JAX stub purely to satisfy the init quorum.
- **`SHARDED=1`:** each host breaks away into its **own single-host slice**
  (`TPU_PROCESS_BOUNDS=1,1,1` — no shared mesh, no quorum) and evaluates 1/8 of
  the data independently; results are merged at the end. This is the fast path.

(An 8B model fits on one host's 4 chips, so we use **data** parallelism across
hosts, not tensor parallelism across all 32 — splitting an 8B over 32 chips
would be communication-bound and *slower*.)

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `DEADLINE_EXCEEDED: SliceBuilder` (single-host init hangs) | You init'd JAX on one host without the quorum. Use the launcher — `SHARDED=1` sets `TPU_PROCESS_BOUNDS=1,1,1`; legacy mode keeps workers alive for quorum. |
| `EngineArgs got unexpected kwarg ...` on workers | Workers ran stale code. `SHARDED` auto-syncs code via scp before fan-out — ensure the repo **and** venv exist on every host. |
| `RESOURCE_EXHAUSTED ... memory space vmem` | Lower `MAX_NUM_SEQS` (back to `16`); don't raise it past ~32. |
| Workers exit non-zero in legacy mode | Expected — their idle stub is SIGTERM'd at ssh teardown. Success = host 0's metric table in its `run.log`. |
| Accuracy lower than the reference | You likely set `IMG_SIZE` too small (downscaling). Drop it (native) or raise it above your image sizes. |
| First sharded run is slow to start | 8 hosts compiling concurrently on the shared JAX cache. One-time; a warm cache (or per-host `JAX_COMPILATION_CACHE_DIR`) is faster. |
| Tail progress live | `tail -f ~/bucket/lmms_eval/<RUN_NAME>/<host>/run.log` |

## Reference result

Qwen3-VL-8B-Instruct, ChartQA test (full 2500, zero-shot, native res, TP=4):

| Metric | Value | ± Stderr |
|---|---|---|
| relaxed_overall | 0.842 | 0.0073 |
| relaxed_human_split | 0.744 | 0.0123 |
| relaxed_augmented_split | 0.940 | 0.0067 |

## Repo layout

| Path | What |
|---|---|
| `examples/eval_qwen3vl_tpu.sh` | the launcher (legacy + `SHARDED` modes) |
| `lmms_eval/models/simple/vllm_tpu.py` | `vllm_tpu` model wrapper (TPU vLLM + `IMG_SIZE`) |
| `lmms_eval/evaluator.py` | data-parallel sharding (`LMMS_DP_RANK`/`LMMS_DP_SIZE`) |
| `tools/merge_shards.py` | merge per-host shard results |
| `examples/build_eval_env_tpu.sh` | build the eval venv |
| `docs/TPU_SETUP.md` | full setup, knobs, multi-host gotchas |
| `lmms_eval/tasks/*/` | task definitions (datasets, prompts, metrics) |

## Deferred / Upstream

- **Deferred:** CoT / judge-server tasks (`mmifeval`, `mm_mt_bench`, `mia_bench`,
  `charxiv*`) need a separate vLLM judge LLM for answer extraction; the launcher
  currently handles zero-shot direct-answer only.
- **Upstream:** forked from [Gabesarch/reason-vlm-eval](https://github.com/Gabesarch/reason-vlm-eval)
  (a fork of lmms-eval); the SLURM/Della/CUDA launchers were removed (see git
  history). Task definitions (`lmms_eval/tasks/`) and upstream model wrappers
  (`lmms_eval/models/`) are unchanged.
