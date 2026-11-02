# Running lmms-eval on TPU (Qwen3-VL)

This fork adds a TPU path on top of the upstream CUDA/SLURM stack:

| Piece | Location |
|---|---|
| Model wrapper | `lmms_eval/models/simple/vllm_tpu.py` (registered as `vllm_tpu`) |
| Launcher | `examples/eval_qwen3vl_tpu.sh` (PROFILE-driven multi-task) |
| Path helper | `set_paths_tpu.sh` (env-var convenience for ad-hoc runs) |
| Env build script | `examples/build_eval_env_tpu.sh` (builds `~/.venvs/qwen3vl-eval`) |

The CUDA/SLURM scripts in `examples/eval_model.sh` etc. are unchanged.

## 1. Prereqs (one-time, per TPU host or worker that will eval)

You need:

- `uv` on `$PATH` (the same `uv` that built the proven vLLM-on-TPU venv —
  typically via `~/.local/bin/env`).
- A clone of the **vlm-tpu** repo with submodules initialized:
  ```bash
  git clone --recursive git@github.com:zlab-princeton/vlm-tpu ~/repo/vlm-tpu
  ```
  In particular, `~/repo/vlm-tpu/tpu-inference` must exist (it's the
  TPU JAX backend that vLLM uses).
- A vLLM source checkout pinned to the Phase-1 commit:
  ```bash
  git clone https://github.com/vllm-project/vllm ~/repo/vllm
  (cd ~/repo/vllm && git checkout 6dc949140)
  ```
- A clone of **this** repo:
  ```bash
  git clone git@github.com:CLRT19/tpu-vero-eval ~/repo/tpu-vero-eval
  ```
- The bucket gcsfuse-mounted at `~/bucket` (so `~/bucket/hf_cache/hub/...`
  and `~/bucket/models/Qwen3-VL-8B-Instruct/` are readable).

## 2. Build the eval venv

`~/.venvs/qwen3vl-inference` is the proven vLLM-on-TPU env (from
`vlm-tpu/docs/qwen3vl/ENVIRONMENTS.md`, env #2) — **don't mutate it.**
Instead, build a parallel venv that includes lmms-eval's Python deps
(accelerate, datasets, qwen-vl-utils, math-verify, …) layered on top
of the same vLLM/jax pins:

```bash
cd ~/repo/tpu-vero-eval
bash examples/build_eval_env_tpu.sh
```

This builds `~/.venvs/qwen3vl-eval` from scratch:

1. Creates a Python 3.12 venv via `uv venv`.
2. Installs the vLLM-TPU requirements under a constraints file pinning
   `jax==0.9.2`, `torch==2.10.0`, `flax==0.12.4`, etc. (so the
   lmms-eval install can't backtrack any of them).
3. Installs editable `vllm` (TPU target) and editable `tpu-inference`.
4. Installs `libtpu==0.0.39` from the jax-releases find-links index.
5. Installs `lmms_eval` (this repo, editable, `--no-deps`) + the
   minimal extras actually missing from the inference env: `accelerate`,
   `datasets==4.8.5`, `qwen-vl-utils==0.0.14`, `math-verify`, `mathruler`,
   `jsonlines`, `sqlitedict`, `pytablewriter`, `nltk`, `sacrebleu`. The
   inference env already provides ~246 packages including `transformers`,
   `torch`, `pillow`, `numpy`, `sentencepiece`, `tiktoken`, `pydantic`,
   `jinja2`, `loguru`, `pyyaml`, `tqdm`, `einops`, `sympy`. If a specific
   task throws `ModuleNotFoundError`, install just that one — don't pull
   the full lmms-eval pyproject (drags in ~50 deps including audio/web
   extras we don't need).

Verify:

```bash
source ~/.venvs/qwen3vl-eval/bin/activate
python -c "import vllm, jax, lmms_eval, accelerate; print(vllm.__version__, jax.__version__)"
# Should print:  0.19.1rc1.dev321+g6dc949140.tpu  0.9.2
```

To rebuild from scratch (e.g. after pulling a new vLLM/tpu-inference SHA):

```bash
bash examples/build_eval_env_tpu.sh --recreate
```

## 3. Stage data (do this once, from a machine that has the HF cache)

Datasets are read offline from `gs://linrong-vlm-tpu-us-central1-a/hf_cache/hub/`
in the standard HF Hub snapshot layout (`datasets--ORG--NAME/snapshots/<sha>/...`).
The 37 lmms-eval datasets and the Qwen3-VL-8B-Instruct weights are already
staged there; if you ever need to re-stage one from Princeton Della:

```bash
# On Della:
LOCAL_HF_HUB="${HF_HOME:-/scratch/gpfs/ZHUANGL/gs1693/hf_cache}/hub"
BUCKET="gs://linrong-vlm-tpu-us-central1-a"
gcloud storage rsync -r \
  "$LOCAL_HF_HUB/datasets--ORG--NAME" \
  "$BUCKET/hf_cache/hub/datasets--ORG--NAME"
```

## 4. Run an eval

Smoke a few examples from the default `chart-ocr` profile:

```bash
cd ~/repo/tpu-vero-eval
LIMIT=4 BATCH=4 bash examples/eval_qwen3vl_tpu.sh
```

Other profiles (see launcher source for the canonical task lists):

```bash
PROFILE=stem           bash examples/eval_qwen3vl_tpu.sh
PROFILE=knowledge-rec  bash examples/eval_qwen3vl_tpu.sh
PROFILE=spatial-action bash examples/eval_qwen3vl_tpu.sh
PROFILE=csg            bash examples/eval_qwen3vl_tpu.sh
PROFILE=all-zs         bash examples/eval_qwen3vl_tpu.sh
```

Explicit task list overrides PROFILE:

```bash
TASKS=chartqa_qwen3vl_zs,evochart_qwen3vl_zs bash examples/eval_qwen3vl_tpu.sh
```

## 5. Knobs

| Env var | Default | When to change |
|---|---|---|
| `MODEL_PATH` | `~/bucket/models/Qwen3-VL-8B-Instruct` | Point at a checkpoint dir |
| `TP` | `4` | Match local chips per host |
| `HBM` | `0.85` | Lower if OOM at `LLM(...)` init |
| `BATCH` | `8` | **Inert** for `vllm_tpu` — it now submits the whole task in one continuous-batched `.chat()` call (kept only for CLI parity) |
| `MAX_MODEL_LEN` | `16384` | Raise for long-prompt tasks |
| `MAX_NUM_BATCHED_TOKENS` | `16384` | **Do not lower** — vLLM enforces it ≥ per-image MM tokens (16k cap for Qwen3-VL; real ChartQA ≈510 tok) |
| `MAX_NUM_SEQS` | `16` | **The real concurrency/vmem knob.** Continuous-batching width; raise (24→32) for throughput, testing vmem headroom |
| `IMG_SIZE` | unset | Fixed SxS image resize → vision encoder compiles once (huge single-host speedup). `512` mirrors the RL recipe but costs ~2.6 acc pts; unset = native res / canonical 0.842. See README → Speed |
| `SHARDED` | `0` | `1` = all hosts eval disjoint data shards in parallel (~8×, uses all 32 chips); merged by `tools/merge_shards.py`. See README → Speed |
| `NUM_HOSTS` | `8` | Worker hosts in the slice (sets the ssh fan-out + `LMMS_DP_SIZE`); override for non-v5p-64 |
| `CHIPS_PER_PROCESS_BOUNDS` | `2,2,1` | Per-host local-chip bounds for `SHARDED` standalone init; must multiply to `TP` |
| `LIMIT` | unset | Cap per-task examples (smoke; global cap, sharded across hosts in SHARDED mode) |
| `RUN_NAME` | `qwen3vl8b_<profile>_<ts>` | Override output dir name |
| `OUTPUT_PATH` | `~/bucket/lmms_eval/<run-name>` | Where logs + metrics land |
| `SYSTEM_PROMPT` | unset | Inline string or path to a file |
| `JAX_COMPILATION_CACHE_DIR` | `gs://.../jax_caches/qwen3vl_eval` | Shared persistent compile cache |

### Safe vmem profile (proven on full ChartQA test split, 2026-05-29)

| Knob | Safe | Why |
|---|---|---|
| `MAX_NUM_SEQS=16` | ✓ | Bounds vLLM's concurrent batch → bounds the compiled attention shape that must fit on-chip vmem |
| `MAX_NUM_BATCHED_TOKENS=16384` | ✓ | Required floor for Qwen3-VL image tokens (also caps per-step encoder work) |
| `HBM=0.85` | ✓ | Inference-only, no train step competing for HBM |

The vmem ceiling is set by the **engine** limits (`MAX_NUM_SEQS`,
`MAX_NUM_BATCHED_TOKENS`) — these fix the compiled XLA shapes. The
lmms-eval `BATCH` (`--batch_size`) is just how many prompts a single
`.chat()` call carries; it does **not** change compiled shapes, and as of
the continuous-batching fix `vllm_tpu` submits the whole task in one call
regardless of `BATCH`.

**Don't use** `MAX_NUM_SEQS=64`: fails mid-run with `RESOURCE_EXHAUSTED:
XLA:TPU compile permanent error. Ran out of memory in memory space vmem.`
when a wider-batch attention shape gets compiled and exceeds the per-chip
vmem (on-chip scratch, distinct from HBM). Lowering `MAX_NUM_BATCHED_TOKENS`
below 16384 is also a trap — vLLM errors at init because the per-MM-item
budget (16384) would exceed it.

**Throughput — the slow path and the fix.** The original ~1.79 s/prompt
(~75 min for 2500 ChartQA) was *not* a hardware limit: the inherited
`generate_until` chopped the task into `BATCH=8` micro-batches and called
`.chat()` ~313 times, so the engine never ran more than 8 of its 16 seqs
and drained to ~1 at every chunk tail (long-output samples under
`temperature=1.0`/`max_new_tokens=1024` hold up the chunk). The eval is
**concurrency-bound, not prefill-bound** — ChartQA images are ~510 tokens
median (max 780), so the 16384-token step budget fits ~30 images. The fix
(`vllm_tpu.generate_until`, one continuous-batched `.chat()`) lets the
engine run at `MAX_NUM_SEQS=16` until the task drains. Expected ≈2–3×
faster inference at `MAX_NUM_SEQS=16`; more if you can raise it. **Measure
before/after with `LIMIT=64`** and watch vLLM's `Processed prompts` tok/s
line (accuracy must stay at `relaxed_overall ≈ 0.842`).

**Reproduced result:** ChartQA `relaxed_overall = 0.842 ± 0.0073`,
`relaxed_human_split = 0.744 ± 0.0123`, `relaxed_augmented_split = 0.940
± 0.0067` (full 2500-example test).

## 6. Deferred (CoT / judge-server tasks)

These tasks need a vLLM judge server (separate text-only LLM) for
answer extraction; the current launcher only handles zero-shot direct
answer generation:

- `mmifeval_qwen3vl_zs` (CoT, judge required)
- `mm_mt_bench_qwen3vl_zs` (CoT, judge required)
- `mia_bench_qwen3vl_zs` (CoT, judge required)
- `charxiv*` (judge required)
- Any `*_cot.yaml` variant

Wiring the judge server is the next step once the zero-shot suite is
green end-to-end.
