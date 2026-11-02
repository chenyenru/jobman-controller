#!/bin/bash
# Build a TPU-side venv for running lmms-eval against Qwen3-VL.
#
# Produces:  ~/.venvs/qwen3vl-eval
#
# The eval venv is built on top of the proven Phase-1 vLLM-on-TPU env
# (the "qwen3vl-inference" recipe from `vlm-tpu/docs/qwen3vl/ENVIRONMENTS.md`,
# env #2), with the lmms-eval Python deps layered on. The vLLM / jax /
# tpu-inference pins are frozen via a constraints file so the lmms-eval
# install can't pull a newer jax or torch and break the TPU backend.
#
# Prereqs (on the TPU host):
#   - uv >= 0.4 on PATH (`pip install uv` or via $HOME/.local/bin/env).
#   - The vlm-tpu repo cloned at $VLM_TPU_REPO with submodules initialized
#     (tpu-inference + vllm checkouts are required as editable sources).
#   - This tpu-vero-eval repo cloned at $EVAL_REPO.
#
# Usage:
#   bash examples/build_eval_env_tpu.sh
#   bash examples/build_eval_env_tpu.sh --recreate   # blow away & rebuild
#
# After completion:
#   source ~/.venvs/qwen3vl-eval/bin/activate
#   python -c "import vllm, jax, lmms_eval; print(vllm.__version__, jax.__version__)"
#   bash examples/eval_qwen3vl_tpu.sh   # smoke (chart-ocr profile)

set -euo pipefail

VENV="${VENV:-$HOME/.venvs/qwen3vl-eval}"
VLM_TPU_REPO="${VLM_TPU_REPO:-$HOME/repo/vlm-tpu}"
EVAL_REPO="${EVAL_REPO:-$HOME/repo/tpu-vero-eval}"
RECREATE=0

for arg in "$@"; do
  case "$arg" in
    --recreate) RECREATE=1 ;;
    *) echo "[ERROR] Unknown arg: $arg" >&2; exit 1 ;;
  esac
done

if [[ ! -d "$VLM_TPU_REPO" ]]; then
  echo "[ERROR] vlm-tpu repo not found at $VLM_TPU_REPO. Set VLM_TPU_REPO=..." >&2
  exit 1
fi
if [[ ! -d "$EVAL_REPO" ]]; then
  echo "[ERROR] tpu-vero-eval repo not found at $EVAL_REPO. Set EVAL_REPO=..." >&2
  exit 1
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "[ERROR] uv not found on PATH. Install: pip install uv (or source ~/.local/bin/env)." >&2
  exit 1
fi

VLLM_SRC="${VLLM_SRC:-$HOME/repo/vllm}"
TPU_INFERENCE_SRC="${TPU_INFERENCE_SRC:-$VLM_TPU_REPO/tpu-inference}"
if [[ ! -d "$VLLM_SRC" ]]; then
  echo "[ERROR] vLLM source checkout not found at $VLLM_SRC. Clone it: " >&2
  echo "         git clone https://github.com/vllm-project/vllm $VLLM_SRC && (cd $VLLM_SRC && git checkout 6dc949140)" >&2
  exit 1
fi
if [[ ! -d "$TPU_INFERENCE_SRC" ]]; then
  echo "[ERROR] tpu-inference source not found at $TPU_INFERENCE_SRC (vlm-tpu submodule)." >&2
  exit 1
fi

if [[ -d "$VENV" ]]; then
  if [[ "$RECREATE" -eq 1 ]]; then
    echo "[INFO] --recreate: removing $VENV"
    rm -rf "$VENV"
  else
    echo "[INFO] $VENV already exists. Pass --recreate to rebuild from scratch."
    exit 0
  fi
fi

# ── Constraints: pin the load-bearing TPU stack so the lmms-eval install
#    can't backtrack jax/torch/vllm to something incompatible.
CONSTRAINTS="$(mktemp /tmp/qwen3vl-eval-constraints.XXXXXX.txt)"
trap "rm -f $CONSTRAINTS" EXIT
cat >"$CONSTRAINTS" <<'EOF'
jax==0.9.2
jaxlib==0.9.2
libtpu==0.0.39
flax==0.12.4
torch==2.10.0
torchvision==0.25.0
transformers==4.57.6
tokenizers==0.22.2
numpy==2.3.5
pillow==12.2.0
EOF

echo "[1/6] Create venv at $VENV (Python 3.12)"
uv venv --python 3.12 "$VENV"

echo "[2/6] Install vLLM TPU runtime deps under the constraints"
# Use the same tpu_local.txt trick as the env 3 recipe (strip the local
# tpu-inference line so the editable install at step 4 doesn't conflict).
TPU_LOCAL="$VLLM_SRC/requirements/tpu_local.txt"
if [[ ! -f "$TPU_LOCAL" ]]; then
  grep -v '^tpu-inference' "$VLLM_SRC/requirements/tpu.txt" > "$TPU_LOCAL"
fi
uv pip install --python "$VENV/bin/python" --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  -c "$CONSTRAINTS" \
  -r "$TPU_LOCAL"

echo "[3/6] Install editable vLLM (TPU target, no-deps)"
VLLM_TARGET_DEVICE=tpu uv pip install --python "$VENV/bin/python" \
  --index-strategy unsafe-best-match --no-deps -e "$VLLM_SRC"

echo "[4/6] Install editable tpu-inference WITH deps (pulls torchax, qwix etc.)"
uv pip install --python "$VENV/bin/python" -c "$CONSTRAINTS" \
  --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  -e "$TPU_INFERENCE_SRC"

echo "[5/6] Install libtpu explicitly (not pulled by [tpu] extras)"
uv pip install --python "$VENV/bin/python" libtpu==0.0.39 \
  -f https://storage.googleapis.com/jax-releases/libtpu_releases.html

echo "[6/6] Install lmms-eval editable (no-deps) + the minimal extras it actually needs"
# The base vLLM-on-TPU env already provides ~246 packages including
# transformers, torch, pillow, numpy, sentencepiece, tiktoken, pydantic,
# jinja2, mpmath, sympy, einops, loguru, pyyaml, tqdm, etc. The list below
# is only the deps that are actually missing AND needed for the zero-shot
# eval path (vllm_tpu wrapper + chartqa/STEM/knowledge-rec/spatial-action/csg
# tasks). Add more only when an import error from a specific task says so.
uv pip install --python "$VENV/bin/python" --no-deps -e "$EVAL_REPO"
uv pip install --python "$VENV/bin/python" -c "$CONSTRAINTS" \
  --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  accelerate \
  datasets==4.8.5 \
  evaluate \
  tenacity \
  decord \
  matplotlib \
  qwen-vl-utils==0.0.14 \
  math-verify==0.9.0 \
  mathruler \
  jsonlines \
  sqlitedict \
  pytablewriter \
  nltk \
  sacrebleu

cat <<EOF

[DONE] Built $VENV
  Python:   $($VENV/bin/python -V)
  Activate: source $VENV/bin/activate
  Smoke:    LIMIT=4 BATCH=4 bash examples/eval_qwen3vl_tpu.sh

Then point set_paths_tpu.sh / examples/eval_qwen3vl_tpu.sh at this venv
(both currently source qwen3vl-inference — swap to qwen3vl-eval). The
launcher does \`source \$HOME/.venvs/qwen3vl-inference/bin/activate\`;
change the path or override via VENV=... in your shell.
EOF
