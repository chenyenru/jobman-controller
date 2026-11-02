#!/usr/bin/env bash
# Build the pinned teacher runtime on one TPU host (idempotent; keyed by RUNTIME_KEY = hash of the manifest's runtime pins):
#   uv Python 3.12.14 venv with vllm-torchtpu (or vllm-tpu) and the model at its pinned Hugging Face revision, downloaded
#   straight to this host (shared path, reused across runs) and checked against the manifest's per-file sha256.
#   (gemma4-e4b-it-aime26-repro-20261025: adapted from qwen38-27b-vero-sft-traces-20261024/code/host_setup.sh)
set -Eeuo pipefail
umask 022
src=${SRC:?}
base=${HOST_BASE:?}
key=${RUNTIME_KEY:?}
models=${MODEL_BASE:?}
ready=$base/runtime/setup-$key.json
if test -f "$ready"; then echo "SETUP_ALREADY_READY $ready"; exit 0; fi
manifest=$src/manifest.json
pyq() { python3 -c "import json,sys;m=json.load(open('$manifest'));print($1)"; }
backend=${BACKEND:-tpu_inference}
if [ "$backend" = torchtpu ]; then
  pkg="vllm-torchtpu==$(pyq "m['runtime_torchtpu']['vllm_torchtpu']")"; extra=$(pyq "' '.join(m['runtime_torchtpu']['extra_packages'])")
  sudo -n loginctl enable-linger rebecca || true   # keep /dev/shm segments of the TP worker processes after SSH sessions end
  mkdir -p /dev/shm/torch_tpu_cache/default
else
  pkg="vllm-tpu==$(pyq "m['runtime']['vllm_tpu']")"; extra=$(pyq "' '.join(m['runtime']['extra_packages'])")
fi
model_repo=$(pyq "m['model']['repo']"); model_rev=$(pyq "m['model']['revision']")
model_dir=$models/$(pyq "m['model']['local_name']")
mkdir -p "$base/runtime" "$models"

echo SETUP_PHASE=disk
# room for the model (minus what is already downloaded) + a runtime venv only when it is not built yet (~6 GB) + shard cache + 2 GB margin
need_gb=$(pyq "m['model']['bytes']//2**30 + m['engine'].get('shard_cache_gib', 8) + 2")
test -x "$base/runtime/venv-$key/bin/python" || need_gb=$((need_gb + 6))
have_gb=$(df -BG --output=avail "$base" | tail -1 | tr -dc 0-9)
have_model_gb=$(du -s -BG "$model_dir" 2>/dev/null | cut -f1 | tr -dc 0-9 || echo 0)
# User 2026-10-26: "if this is the case it should delete the 52gb qwen model". Short on disk -> remove the distillation's host caches
# (Qwen3.8-27B weights + its Vero shard cache; re-downloaded by that run's own setup if it lands here again). Safe: this slice was
# claimed with every host's chips idle and under a Jobman claim, so the distillation is not running on it.
if (( have_gb + ${have_model_gb:-0} < need_gb )); then
  for d in /home/rebecca/qwen38-chartqa/models/Qwen3.8-27B-1d4bf0f2ff60 /home/rebecca/qwen38-vero-sft/shards; do
    if test -d "$d"; then echo "SETUP_RECLAIM removing $d ($(du -s -BG "$d" | cut -f1))"; rm -rf "$d"; fi
  done
  have_gb=$(df -BG --output=avail "$base" | tail -1 | tr -dc 0-9)
fi
if (( have_gb + ${have_model_gb:-0} < need_gb )); then
  echo "SETUP_FAILED disk: ${have_gb} GB free + ${have_model_gb:-0} GB already downloaded < ${need_gb} GB needed"; exit 3
fi

export UV_HTTP_TIMEOUT=120 UV_HTTP_RETRIES=3 UV_TORCH_BACKEND=cpu
uv=${UV:-/home/rebecca/.local/bin/uv}
if ! test -x "$uv"; then curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/home/rebecca/.local/bin sh; fi
"$uv" python find 3.12.14 >/dev/null 2>&1 || "$uv" python install 3.12.14
venv=$base/runtime/venv-$key
test -x "$venv/bin/python" || "$uv" venv --python 3.12.14 "$venv"
py=$venv/bin/python
echo SETUP_PHASE=pip
# shellcheck disable=SC2086
"$uv" pip install --python "$py" "$pkg" $extra

echo SETUP_PHASE=model
HF_HUB_ENABLE_HF_TRANSFER=1 "$py" -c "from huggingface_hub import snapshot_download as s; s('$model_repo', revision='$model_rev', local_dir='$model_dir', max_workers=16)"

echo SETUP_PHASE=verify
"$py" - "$manifest" "$model_dir" "$ready" "$src" <<'PY'
import concurrent.futures, hashlib, importlib.metadata as m, json, pathlib, sys
manifest, model_dir, ready, src = sys.argv[1:5]
man = json.loads(open(manifest).read())
def sha(p):
  h = hashlib.sha256()
  with open(p, 'rb') as f:
    for b in iter(lambda: f.read(1 << 24), b''):
      h.update(b)
  return h.hexdigest()
files = man['model']['files']
with concurrent.futures.ThreadPoolExecutor(16) as ex:
  got = dict(zip(files, ex.map(lambda f: sha(pathlib.Path(model_dir) / f), files)))
bad = [f for f, want in files.items() if got[f] != want]
assert not bad, f'model files differ from the manifest: {bad}'
sys.path.insert(0, src)
assert len(json.loads((pathlib.Path(src) / 'minerva4_examples.json').read_text())['examples']) == 4  # the staged few-shot file is readable
def version(n):
  try:
    return m.version(n)
  except m.PackageNotFoundError:
    return None
versions = {n: version(n) for n in ('vllm-tpu', 'vllm-torchtpu', 'vllm-torchtpu-core', 'torch-tpu', 'vllm', 'tpu-inference', 'jax', 'jaxlib', 'libtpu',
                                    'transformers', 'torch')}
import os
if os.environ.get('BACKEND') == 'torchtpu':
  assert versions['vllm-torchtpu'] == man['runtime_torchtpu']['vllm_torchtpu'], versions
else:
  assert versions['vllm-tpu'] == man['runtime']['vllm_tpu'], versions
pathlib.Path(ready).write_text(json.dumps(dict(versions=versions, model_dir=model_dir), indent=2))
print('SETUP_READY ' + json.dumps(versions))
PY
