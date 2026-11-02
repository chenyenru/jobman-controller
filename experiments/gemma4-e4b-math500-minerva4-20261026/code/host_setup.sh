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
# gemma4-e4b-aime26-minerva4-20261026: every model in m['models'] (each host serves one; both are staged so any host can)
model_names=$(pyq "' '.join(sorted(m['models']))")
mkdir -p "$base/runtime" "$models"

echo SETUP_PHASE=disk
# room for the model (minus what is already downloaded) + a runtime venv only when it is not built yet (~6 GB) + shard cache + 2 GB margin
need_gb=$(pyq "sum(x['bytes'] for x in m['models'].values())//2**30 + m['engine'].get('shard_cache_gib', 8) + 2")
test -x "$base/runtime/venv-$key/bin/python" || need_gb=$((need_gb + 6))
have_gb=$(df -BG --output=avail "$base" | tail -1 | tr -dc 0-9)
have_model_gb=0; for n in $model_names; do g=$(du -s -BG "$models/$(pyq "m['models']['$n']['local_name']")" 2>/dev/null | cut -f1 | tr -dc 0-9 || echo 0); have_model_gb=$((have_model_gb + ${g:-0})); done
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
for n in $model_names; do
  "$py" -c "import json;from huggingface_hub import snapshot_download as s;x=json.load(open('$manifest'))['models']['$n'];s(x['repo'], revision=x['revision'], local_dir='$models/'+x['local_name'], max_workers=16)"
done

echo SETUP_PHASE=verify
"$py" - "$manifest" "$models" "$ready" "$src" <<'PY'
import concurrent.futures, hashlib, importlib.metadata as m, json, pathlib, sys
manifest, models_base, ready, src = sys.argv[1:5]
man = json.loads(open(manifest).read())
def sha(p):
  h = hashlib.sha256()
  with open(p, 'rb') as f:
    for b in iter(lambda: f.read(1 << 24), b''):
      h.update(b)
  return h.hexdigest()
for name, mod in man['models'].items():
  files, model_dir = mod['files'], pathlib.Path(models_base) / mod['local_name']
  with concurrent.futures.ThreadPoolExecutor(16) as ex:
    got = dict(zip(files, ex.map(lambda f: sha(model_dir / f), files)))
  bad = [f for f, want in files.items() if got[f] != want]
  assert not bad, f'{name} model files differ from the manifest: {bad}'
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
pathlib.Path(ready).write_text(json.dumps(dict(versions=versions, models={n: x['local_name'] for n, x in man['models'].items()}), indent=2))
print('SETUP_READY ' + json.dumps(versions))
PY
