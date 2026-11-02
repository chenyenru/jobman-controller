#!/usr/bin/env bash
# Isolated, single-host Geo3K validation. Never changes TPU lifecycle.
set -euo pipefail
ROOT=/home/rebecca/four-experiments-20260905/geo3k
cd "$ROOT"
exec 9>bootstrap.lock
flock -n 9 || exit 0
test "$(curl -fsS -H Metadata-Flavor:Google http://metadata.google.internal/computeMetadata/v1/instance/zone | sed 's|.*/||; s/-[^-]*$//')" = us-east5
test "$(stat -f -c %T "$ROOT")" = ext2/ext3
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HOME="$ROOT/hf-cache"
export HF_DATASETS_CACHE="$ROOT/hf-cache/datasets"
export PYTHONUNBUFFERED=1
if ! test -x "$ROOT/bin/uv"; then
  curl -LsSf https://astral.sh/uv/install.sh | UV_UNMANAGED_INSTALL="$ROOT/bin" sh
fi
UV="$ROOT/bin/uv"
"$UV" venv --python 3.12 "$ROOT/venv"
"$UV" pip install --python "$ROOT/venv/bin/python" -e "$ROOT/code/vendor/tunix" -e "$ROOT/code" 'jaxlib==0.9.2' 'libtpu==0.0.39' 'kagglesdk<0.1.24' tensorboard importlib_resources pytest -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
export PATH="$ROOT/venv/bin:$PATH"
python - <<'PY'
from pathlib import Path
from huggingface_hub import snapshot_download
from datasets import load_dataset
root = Path('/home/rebecca/four-experiments-20260905/geo3k')
snapshot_download('Qwen/Qwen3-VL-2B-Instruct', revision='89644892e4d85e24eaac8bacfd4f463576704203', token=False,
                  local_dir=root / 'model', allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja'])
if not (root / 'dataset' / 'dataset_dict.json').exists():
    ds = load_dataset('hiyouga/geometry3k', revision='fd21e533e1e50d0662a2bf7b223e60511bd5f8b7', token=False)
    ds.save_to_disk(str(root / 'dataset'))
print('PUBLIC_HF_DATA_READY', flush=True)
PY
cd "$ROOT/code"
python -m pytest tests/geo3k_reward_test.py tests/geo3k_config_test.py tests/geo3k_data_test.py -q
if sudo -n fuser /dev/accel* /dev/vfio/[0-9]* >/dev/null 2>&1; then
  echo 'VALIDATION_BLOCKED: TPU devices already owned'; exit 1
fi
unset TPU_PROCESS_BOUNDS TPU_CHIPS_PER_PROCESS_BOUNDS TPU_VISIBLE_CHIPS TPU_PROCESS_ADDRESSES CLOUD_TPU_TASK_ID JAX_COORDINATOR_ADDRESS JAX_PROCESS_COUNT JAX_PROCESS_INDEX
python scripts/grpo_multihost_preflight.py --collective --expected-workers 1 --expected-local-devices 8
if test "${GEO3K_PREPARE_ONLY:-0}" = 1; then
  echo 'GEO3K_STANDBY_PREFLIGHT_COMPLETE'
  exit 0
fi
python -m qwen3vl.grpo --config config/grpo/geo3k-2b.yaml \
  --set "model.path=$ROOT/model" --set "data.id=$ROOT/dataset" \
  --set "checkpoint.directory=$ROOT/validation-checkpoints"
echo 'GEO3K_TWO_STEP_VALIDATION_COMPLETE'
