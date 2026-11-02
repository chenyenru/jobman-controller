#!/usr/bin/env bash
set -Eeuo pipefail
readonly root=/home/rebecca/qwen3vl-chartqa-v6e16-west4-20260914
readonly source_sha=ae7b5208c2c09310565126d51bf90c78801797921ac44b87c89a28b8fc9df63a
readonly runtime_sha=a5ad29a3dccf12bbb610f2f4a6be4dd6cd834c0e2429cf41ad267592b296730b
readonly dataset_revision=b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5
readonly model_revision=0c351dd01ed87e9c1b53cbc748cba10e6187ff3b
mkdir -p "$root"
exec 9>"$root/prepare.lock"
flock -n 9 || exit 75
test "$(curl -fsS -H Metadata-Flavor:Google http://metadata.google.internal/computeMetadata/v1/instance/zone | sed 's|.*/||')" = europe-west4-a
test "$(findmnt -no SOURCE /home/rebecca/bucket)" = rebecca_europe_west4
test "$(gcloud storage buckets describe gs://rebecca_europe_west4 --format='value(location)')" = EUROPE-WEST4
python3 - <<'PY'
from pathlib import Path
import subprocess
p=[str(x) for x in Path('/dev/vfio').iterdir() if x.name.isdecimal()]
assert len(p)==4,p
r=subprocess.run(['sudo','-n','fuser',*p],capture_output=True,text=True)
assert r.returncode==1 and not r.stdout.strip() and not r.stderr.strip(),(r.returncode,r.stdout,r.stderr)
PY
echo "$source_sha  $root/source.tar.gz" | sha256sum -c --status
echo "$runtime_sha  $root/deployed-versions.json" | sha256sum -c --status
if ! test -x "$root/bin/uv"; then
  curl -LsSf https://astral.sh/uv/install.sh | UV_UNMANAGED_INSTALL="$root/bin" sh
fi
if ! test -x "$root/venv/bin/python"; then
  "$root/bin/uv" venv --python 3.12 "$root/venv"
fi
python3 - "$root/deployed-versions.json" "$root/runtime-constraints.txt" "$root/runtime-requirements.txt" <<'PY'
import json,re,sys
versions=json.load(open(sys.argv[1]))
assert all(re.fullmatch(r'[A-Za-z0-9_.-]+',k) and re.fullmatch(r'[A-Za-z0-9_.+!-]+',v) for k,v in versions.items())
open(sys.argv[2],'w').writelines(f'{k}=={v}\n' for k,v in sorted(versions.items()))
open(sys.argv[3],'w').writelines(f'{k}=={v}\n' for k,v in sorted(versions.items()) if k not in {'qwen3vl-tpu','google-tunix'})
PY
source="$root/source-$source_sha"
if ! test -d "$source"; then
  mkdir "$source.staging"
  tar -xzf "$root/source.tar.gz" --no-same-owner --no-same-permissions -C "$source.staging"
  mv "$source.staging" "$source"
fi
"$root/bin/uv" pip install --default-index https://pypi.org/simple \
  --constraint "$root/runtime-constraints.txt" --python "$root/venv/bin/python" \
  -e "$source/vendor/tunix" -e "$source" --requirement "$root/runtime-requirements.txt"
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HOME="$root/hf-cache" HF_DATASETS_CACHE="$root/hf-cache/datasets"
model="$root/model/Qwen3-VL-8B-Instruct"
if ! test -s "$model/model.safetensors.index.json"; then
  "$root/venv/bin/python" - "$model" "$model_revision" <<'PY'
from huggingface_hub import snapshot_download
import sys
snapshot_download('Qwen/Qwen3-VL-8B-Instruct', revision=sys.argv[2], local_dir=sys.argv[1], token=False)
PY
fi
if ! test -s "$root/dataset/dataset_dict.json"; then
  JAX_PLATFORMS=cpu "$root/venv/bin/python" - "$root/dataset" "$dataset_revision" <<'PY'
from datasets import load_dataset
import sys
data=load_dataset('HuggingFaceM4/ChartQA',revision=sys.argv[2],token=False)
assert len(data['train'])==28299 and len(data['val'])==1920 and len(data['test'])==2500
assert data['train'][0]['image'].size[0]>0
data.save_to_disk(sys.argv[1])
PY
fi
JAX_PLATFORMS=cpu "$root/venv/bin/python" - "$root" "$source" "$source_sha" "$runtime_sha" "$dataset_revision" "$model_revision" <<'PY'
import hashlib,importlib.metadata as m,json,socket,sys,time
from pathlib import Path
from datasets import load_from_disk
root,source,source_sha,runtime_sha,dataset_revision,model_revision=sys.argv[1:]
assert len(load_from_disk(root+'/dataset')['train'])==28299
versions=json.loads(Path(root+'/deployed-versions.json').read_text())
assert all(m.version(k)==v for k,v in versions.items())
model=Path(root+'/model/Qwen3-VL-8B-Instruct')
assert (model/'config.json').is_file() and (model/'model.safetensors.index.json').is_file()
proof=dict(schema=1,host=socket.gethostname(),prepared_at=time.time(),source=source,
 source_sha256=source_sha,runtime_sha256=runtime_sha,dataset_revision=dataset_revision,
 model_revision=model_revision,dataset_train_rows=28299,
 model_config_sha256=hashlib.sha256((model/'config.json').read_bytes()).hexdigest(),
 model_index_sha256=hashlib.sha256((model/'model.safetensors.index.json').read_bytes()).hexdigest())
Path(root+'/prepared.json').write_text(json.dumps(proof,sort_keys=True))
print(json.dumps(proof,sort_keys=True),flush=True)
PY
echo CHARTQA_PREPARED
