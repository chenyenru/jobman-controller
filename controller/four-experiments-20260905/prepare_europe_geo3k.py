"""Prepare public dependencies/artifacts directly on the assigned Europe TPU.

No controller payload relay, private source upload, checkpoint upload, or TPU
lifecycle operation. This is preparation, not proof of a runnable GRPO task.
"""
import shlex
import subprocess

TPU='rebecca-jobman-refresh-failed-europe-v6e32-x1-20260905-r1-1'
ROOT='/home/rebecca/four-experiments-20260905/geo3k'
SCRIPT=r'''
set -euo pipefail
ROOT=/home/rebecca/four-experiments-20260905/geo3k
cd "$ROOT"
exec 9>public-prepare.lock
flock -n 9 || exit 0
test "$(curl -fsS -H Metadata-Flavor:Google http://metadata.google.internal/computeMetadata/v1/instance/zone | sed 's|.*/||')" = europe-west4-a
test "$(stat -f -c %T "$ROOT")" = ext2/ext3
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_ETAG_TIMEOUT=60 HF_HUB_DOWNLOAD_TIMEOUT=120
export HF_HOME="$ROOT/hf-cache" HF_DATASETS_CACHE="$ROOT/hf-cache/datasets" PYTHONUNBUFFERED=1
if ! test -x "$ROOT/bin/uv"; then
  curl -LsSf https://astral.sh/uv/install.sh | UV_UNMANAGED_INSTALL="$ROOT/bin" sh
fi
if ! test -x "$ROOT/venv/bin/python"; then
  "$ROOT/bin/uv" venv --python 3.12 "$ROOT/venv"
fi
"$ROOT/bin/uv" pip install --python "$ROOT/venv/bin/python" \
  'jax==0.9.2' 'jaxlib==0.9.2' 'libtpu==0.0.39' 'flax==0.12.4' \
  'datasets==4.8.5' huggingface-hub 'transformers<=4.57.1' \
  mathruler pylatexenc optax orbax-checkpoint safetensors pillow pytest \
  -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
JAX_PLATFORMS=cpu "$ROOT/venv/bin/python" - <<'PY'
import json, shutil, socket
from pathlib import Path
from huggingface_hub import snapshot_download
from datasets import load_dataset
root=Path('/home/rebecca/four-experiments-20260905/geo3k')
assert shutil.disk_usage(root).free>12*1024**3
model_revision='89644892e4d85e24eaac8bacfd4f463576704203'
dataset_revision='fd21e533e1e50d0662a2bf7b223e60511bd5f8b7'
snapshot_download('Qwen/Qwen3-VL-2B-Instruct',revision=model_revision,token=False,
    local_dir=root/'model',allow_patterns=['*.json','*.safetensors','*.txt','*.jinja'])
if not (root/'dataset'/'dataset_dict.json').exists():
    data=load_dataset('hiyouga/geometry3k',revision=dataset_revision,token=False)
    assert len(data['train'])==2101 and len(data['test'])==601
    data.save_to_disk(str(root/'dataset'))
result=dict(host=socket.gethostname(),model_revision=model_revision,
    dataset_revision=dataset_revision,public_artifacts_prepared=True,
    grpo_runtime_validated=False,private_source_staged=False)
(root/'public-artifacts.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result),flush=True)
PY
echo EUROPE_GEO3K_PUBLIC_ARTIFACTS_PREPARED
'''

if __name__=='__main__':
    flags=['--project=vision-mix','--zone=europe-west4-a']
    state=subprocess.check_output(['gcloud','compute','tpus','tpu-vm','describe',TPU,
        *flags,'--format=value(state)'],text=True).strip()
    assert state=='READY',state
    command=f'mkdir -p {ROOT}\nnohup bash -c '+shlex.quote(SCRIPT)+f' >>{ROOT}/public-prepare.log 2>&1 </dev/null & echo PREPARE_PID=$!'
    subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',TPU,*flags,
        '--worker=all','--command='+command],check=True)
