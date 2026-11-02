#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/home/rebecca/geo3k-8b-v5p64-20261009
cd "$ROOT"
exec 9>prepare.lock
flock -n 9 || exit 75
export HF_HOME="$ROOT/hf-cache" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONUNBUFFERED=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
if ! test -x "$ROOT/bin/uv"; then curl -LsSf https://astral.sh/uv/install.sh | UV_UNMANAGED_INSTALL="$ROOT/bin" sh; fi
if ! test -x "$ROOT/venv/bin/python"; then "$ROOT/bin/uv" venv --python 3.12 "$ROOT/venv"; fi
"$ROOT/bin/uv" pip install --default-index https://pypi.org/simple --python "$ROOT/venv/bin/python" -e "$ROOT/source/vendor/tunix" -e "$ROOT/source" 'jaxlib==0.9.2' 'libtpu==0.0.39' 'kagglesdk<0.1.24' google-cloud-storage google-crc32c pytest
JAX_PLATFORMS=cpu "$ROOT/venv/bin/python" - <<'PY'
from pathlib import Path
import json,hashlib,importlib.metadata as md
from huggingface_hub import snapshot_download
from datasets import load_dataset
R=Path('/home/rebecca/geo3k-8b-v5p64-20261009');p=json.loads((R/'protocol.json').read_text())
snapshot_download(p['model']['id'],revision=p['model']['revision'],token=False,local_dir=R/'model',allow_patterns=['*.json','*.safetensors','*.txt','*.jinja'])
if not (R/'dataset/dataset_dict.json').exists():
 d=load_dataset(p['dataset']['id'],revision=p['dataset']['revision'],token=False)
 assert len(d['train'])==2101 and len(d['test'])==601
 d.save_to_disk(str(R/'dataset'))
from datasets import load_from_disk
d=load_from_disk(str(R/'dataset'))
fp={k:d[k]._fingerprint for k in ('train','test')}
assert fp==p['dataset']['fingerprints'],fp
tpl=json.loads((R/'model/chat_template.json').read_text())['chat_template']
assert hashlib.sha256(tpl.encode()).hexdigest()==p['template_sha256']
from google.cloud import storage
import sys;sys.path.insert(0,str(R))
from checkpoint_archive import checked_bucket
bucket,region=checked_bucket(storage.Client(),p['recovery']['bucket'])
(R/'prepared.json').write_text(json.dumps({'ready':True,'protocol_sha256':hashlib.sha256((R/'protocol.json').read_bytes()).hexdigest(),'bucket_region':region,'dataset_fingerprints':fp,'versions':{k:md.version(k) for k in ['jax','jaxlib','flax','grain','mathruler','transformers','datasets','wandb']}}))
print('BASELINE_PREPARED',flush=True)
PY
