#!/usr/bin/env bash
# Build the pinned ChartQA eval runtime on one TPU host (idempotent; keyed by SETUP_KEY):
#   uv Python 3.12.14 venv with vllm-tpu (manifest runtime pins), the model at its pinned Hugging Face revision and the
#   ChartQA test parquet at its pinned revision, both downloaded straight from Hugging Face to this host's disk (no bucket
#   copy, nothing uploaded anywhere) and checked against the manifest's sha256 values.
set -Eeuo pipefail
umask 022
src=${SRC:?}
base=${HOST_BASE:?}
key=${SETUP_KEY:?}
ready=$base/runtime/setup-$key.json
if test -f "$ready"; then echo "SETUP_ALREADY_READY $ready"; exit 0; fi
manifest=$src/manifest.json
pyq() { python3 -c "import json,sys;m=json.load(open('$manifest'));print($1)"; }
vllm_tpu=$(pyq "m['runtime']['vllm_tpu']")
model_repo=$(pyq "m['model']['repo']"); model_rev=$(pyq "m['model']['revision']")
ds_repo=$(pyq "m['dataset']['repo']"); ds_rev=$(pyq "m['dataset']['revision']"); ds_file=$(pyq "m['dataset']['file']")
model_dir=$base/models/$(pyq "m['model']['local_name']")
ds_dir=$base/data/$ds_rev
mkdir -p "$base/runtime" "$base/models" "$ds_dir"

echo SETUP_PHASE=disk
need_gb=$(pyq "m['model']['bytes']//2**30 + 12")
have_gb=$(df -BG --output=avail "$base" | tail -1 | tr -dc 0-9)
have_model_gb=$(du -s -BG "$model_dir" 2>/dev/null | cut -f1 | tr -dc 0-9 || echo 0)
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
"$uv" pip install --python "$py" "vllm-tpu==$vllm_tpu" 'pillow' 'pyarrow' 'huggingface_hub[hf_transfer]'

echo SETUP_PHASE=dataset
if ! test -f "$ds_dir/$ds_file"; then
  HF_HUB_ENABLE_HF_TRANSFER=1 "$py" -c "from huggingface_hub import hf_hub_download as d; d('$ds_repo', '$ds_file', repo_type='dataset', revision='$ds_rev', local_dir='$ds_dir')"
fi

echo SETUP_PHASE=model
HF_HUB_ENABLE_HF_TRANSFER=1 "$py" -c "from huggingface_hub import snapshot_download as s; s('$model_repo', revision='$model_rev', local_dir='$model_dir', max_workers=16)"

echo SETUP_PHASE=verify
"$py" - "$manifest" "$model_dir" "$ds_dir/$ds_file" "$ready" <<'PY'
import concurrent.futures, hashlib, importlib.metadata as m, json, pathlib, sys
manifest, model_dir, ds_path, ready = sys.argv[1:5]
man = json.loads(open(manifest).read())
def sha(p):
  h = hashlib.sha256()
  with open(p, 'rb') as f:
    for b in iter(lambda: f.read(1 << 24), b''):
      h.update(b)
  return h.hexdigest()
assert sha(ds_path) == man['dataset']['sha256'], 'dataset sha256'
files = man['model']['files']
with concurrent.futures.ThreadPoolExecutor(16) as ex:
  got = dict(zip(files, ex.map(lambda f: sha(pathlib.Path(model_dir) / f), files)))
bad = [f for f, want in files.items() if got[f] != want]
assert not bad, f'model files differ from the manifest: {bad}'
def version(n):
  try:
    return m.version(n)
  except m.PackageNotFoundError:
    return None
versions = {n: version(n) for n in ('vllm-tpu', 'vllm', 'tpu-inference', 'jax', 'jaxlib', 'libtpu', 'transformers', 'torch', 'torchax')}
want = man['runtime']
assert versions['vllm-tpu'] == want['vllm_tpu'] and versions['tpu-inference'] == want['tpu_inference'], versions
pathlib.Path(ready).write_text(json.dumps(dict(versions=versions, model_dir=model_dir, dataset=ds_path), indent=2))
print('SETUP_READY ' + json.dumps(versions))
PY
