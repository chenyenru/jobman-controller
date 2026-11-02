"""Durable, no-GCS AIME 2024 k=1 evaluation of the pinned Gemma SFT model."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import stat
import subprocess
import tarfile
import tempfile
import time

from jobman.board import build_snapshot, load_registry
from jobman.external import ExternalRuns


HERE = Path(__file__).resolve().parent
REPO = Path("/home/rebecca/repo/AfterPretraining")
EXPERIMENT = "gemma3-1b-pt-posttraining98k-sft-aime2024-k1-20260906"
SHARD = "aime2024-k1-seed0"
ADAPTER = "gemma-posttraining98k-aime2024-k1"
MODEL_REPO = "dureduck/gemma-3-1b-pt-PostTraining9.8K-SFT"
MODEL_REVISION = "3db8d76b74604b9b9b6f2035fb57d05ddf25c35e"
RESULT_REPO = "dureduck/gemma-3-1b-pt-PostTraining9.8K-SFT-AIME2024-k1"
OLMES_REVISION = "5a51f502d463b8cdc4a2dcad7d7096c41ff1197e"
HF_TOKEN = Path("/home/rebecca/.cache/huggingface/token")
REMOTE_BASE = "/home/rebecca/jobman-gemma-aime24-k1"
ACTIVE = {"LAUNCHING", "RUNNING", "UNKNOWN"}

SOURCE_FILES = (
    "eval/__init__.py",
    "eval/backend.py",
    "eval/easydel_compat.py",
    "eval/engine.py",
    "eval/olmo3_rmsnorm_compat.py",
    "eval/setup.sh",
)

RUNNER = r'''#!/usr/bin/env python3
import hashlib,json,os,shutil,sys
from pathlib import Path

TASK='aime:2024::olmo3:adapt'
MODEL='dureduck/gemma-3-1b-pt-PostTraining9.8K-SFT'
REVISION='3db8d76b74604b9b9b6f2035fb57d05ddf25c35e'

def main(path):
  config=json.loads(Path(path).read_text())
  expected={'model':MODEL,'model_revision':REVISION,'tasks':[TASK],
            'expected_sample_count':30,'expected_request_count':30,
            'generation_seed':0,'generation_shard_count':1,'generation_shard_index':0}
  for key,value in expected.items():
    if config.get(key)!=value:raise RuntimeError('invalid k=1 contract at '+key)
  olmes=Path(config['olmes_dir']).resolve();sys.path.insert(0,str(olmes))
  from oe_eval.configs.tasks import TASK_CONFIGS
  task=TASK_CONFIGS[TASK]
  generation=task.get('generation_kwargs',{})
  if generation.get('repeats')!=32 or generation.get('temperature')!=0.6:
    raise RuntimeError('pinned OLMES AIME generation recipe changed')
  task['generation_kwargs'].update(repeats=1)
  task['metric_kwargs']['pass_at_ks']=[1]
  task['primary_metric']='pass_at_1'
  from huggingface_hub import snapshot_download
  snapshot=Path(snapshot_download(repo_id=MODEL,revision=REVISION,token=os.environ.get('HF_TOKEN'))).resolve()
  if snapshot.name!=REVISION:raise RuntimeError('Hugging Face snapshot revision mismatch')
  model_dir=Path(config['local_output_dir']).resolve().parent/'model'
  model_dir.mkdir(parents=True,exist_ok=True)
  for source in snapshot.iterdir():
    target=model_dir/source.name
    if target.exists() or target.is_symlink():continue
    if source.name=='config.json':shutil.copy2(source,target)
    else:target.symlink_to(source.resolve(),target_is_directory=source.is_dir())
  model_config_path=model_dir/'config.json'
  model_config=json.loads(model_config_path.read_text())
  if model_config.get('quantization_config') is None:model_config.pop('quantization_config',None)
  model_config_path.write_text(json.dumps(model_config,indent=2,sort_keys=True)+'\n')
  config['model']=str(model_dir)
  os.environ['ENABLE_DISTRIBUTED_INIT']='0'
  os.environ['JAX_PLATFORMS']='tpu'
  import easydel
  import jax
  if jax.process_count()!=1 or jax.device_count()!=8 or jax.local_device_count()!=8:
    raise RuntimeError('AIME task requires one v6e-8 host with eight local devices')
  from eval.engine import _restore_returned_metrics,_run_worker
  output=Path(config['local_output_dir']);result=_run_worker(config)
  _restore_returned_metrics(result,output)
  requests=list(output.glob('task-*-requests.jsonl'))
  predictions=list(output.glob('task-*-predictions.jsonl'))
  if len(requests)!=1 or len(predictions)!=1 or not (output/'metrics.json').is_file():
    raise RuntimeError('evaluation did not produce the exact result surface')
  request_rows=[json.loads(line) for line in requests[0].read_text().splitlines()]
  prediction_rows=[json.loads(line) for line in predictions[0].read_text().splitlines()]
  if len(request_rows)!=30 or len(prediction_rows)!=30:
    raise RuntimeError('k=1 must produce exactly 30 requests and 30 predictions')
  manifest={'version':1,'task':TASK,'model_repo':MODEL,'model_revision':REVISION,
            'generation_seed':0,'k':1,'request_count':30,'prediction_count':30,
            'requests_sha256':hashlib.sha256(requests[0].read_bytes()).hexdigest(),
            'predictions_sha256':hashlib.sha256(predictions[0].read_bytes()).hexdigest(),
            'metrics_sha256':hashlib.sha256((output/'metrics.json').read_bytes()).hexdigest(),
            'gcs_access':False,'transport':'direct-hugging-face'}
  payload=json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()
  manifest['manifest_sha256']=hashlib.sha256(payload).hexdigest()
  (output/'protocol-manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
  return output,manifest

if __name__=='__main__':
  output,manifest=main(sys.argv[1])
  print('GEMMA_AIME24_RESULT='+json.dumps(manifest,sort_keys=True,separators=(',',':')),flush=True)
'''

LAUNCH = r'''#!/usr/bin/env bash
set -Eeuo pipefail
: "${JOBMAN_GEMMA_AIME_RUN_ID:?}"
: "${JOBMAN_GEMMA_AIME_CLAIM:?}"
: "${JOBMAN_GEMMA_AIME_TPU:?}"
: "${JOBMAN_GEMMA_AIME_INSTANCE:?}"
: "${JOBMAN_GEMMA_AIME_ZONE:?}"
: "${JOBMAN_GEMMA_AIME_SOURCE:?}"
: "${JOBMAN_GEMMA_AIME_SOURCE_SHA:?}"
: "${JOBMAN_GEMMA_AIME_TOKEN:?}"
readonly root="/home/rebecca/jobman-gemma-aime24-k1/${JOBMAN_GEMMA_AIME_RUN_ID}"
readonly marker="$root/runtime.json"
write_marker() {
  python3 - "$marker" "$1" "${2:-}" <<'PY'
import json,os,sys,time
from pathlib import Path
p=Path(sys.argv[1]);p.parent.mkdir(parents=True,exist_ok=True)
value={'version':1,'state':sys.argv[2],'run_id':os.environ['JOBMAN_GEMMA_AIME_RUN_ID'],
       'claim_token':os.environ['JOBMAN_GEMMA_AIME_CLAIM'],'observed_at':time.time(),
       'model_repo':'dureduck/gemma-3-1b-pt-PostTraining9.8K-SFT',
       'model_revision':'3db8d76b74604b9b9b6f2035fb57d05ddf25c35e','gcs_access':False}
if sys.argv[3]:value['completion']=json.loads(sys.argv[3])
q=p.with_suffix('.tmp');q.write_text(json.dumps(value,sort_keys=True)+'\n');q.replace(p)
PY
}
trap 'write_marker FAILED' ERR
zone="$(curl -fsS -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/zone)"
name="$(curl -fsS -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/name)"
test "${zone##*/}" = "$JOBMAN_GEMMA_AIME_ZONE"
test "$name" = "$JOBMAN_GEMMA_AIME_INSTANCE"
mkdir -p "$root"
case "$(findmnt -T "$root" -n -o FSTYPE)" in ext4|xfs|btrfs) ;; *) exit 74 ;; esac
test "$(sha256sum "$JOBMAN_GEMMA_AIME_SOURCE" | awk '{print $1}')" = "$JOBMAN_GEMMA_AIME_SOURCE_SHA"
shopt -s nullglob; devices=(/dev/vfio/[0-9]*); shopt -u nullglob
test "${#devices[@]}" = 8
if sudo -n fuser "${devices[@]}" >/dev/null 2>&1; then
  echo 'TPU occupied' >&2
  exit 75
else
  fuser_status=$?
  test "$fuser_status" -eq 1
fi
umask 077
mkdir -p "$root/source" "$root/output" "$root/hf-cache"
tar -xzf "$JOBMAN_GEMMA_AIME_SOURCE" -C "$root/source"
test -f "$root/source/source-manifest.json"
if [[ ! -x /home/rebecca/.local/bin/uv ]]; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/home/rebecca/.local/bin sh
fi
/home/rebecca/.local/bin/uv python install 3.12
readonly venv=/home/rebecca/.venvs/gemma-aime24-k1
if [[ ! -x "$venv/bin/python" ]]; then /home/rebecca/.local/bin/uv venv --seed --python 3.12 "$venv"; fi
PIP_NO_CACHE_DIR=1 EVAL_PYTHON_BIN="$venv/bin/python" OLMES_REV=5a51f502d463b8cdc4a2dcad7d7096c41ff1197e \
  OLMES_DIR="$root/source/eval/olmes" bash "$root/source/eval/setup.sh"
export PATH="$venv/bin:$PATH" PYTHONPATH="$root/source" HF_HOME="$root/hf-cache"
export HF_TOKEN="$(cat "$JOBMAN_GEMMA_AIME_TOKEN")" TOKENIZERS_PARALLELISM=false
# A single-host v6e-8 exposes its complete topology through libtpu.  Explicit
# chip maps are for sliced/multi-host layouts and can reorder index_on_host on
# this topology, so remove any inherited overrides before JAX initializes.
unset TPU_PROCESS_BOUNDS TPU_CHIPS_PER_PROCESS_BOUNDS TPU_VISIBLE_CHIPS
write_marker RUNNING
"$venv/bin/python" -u "$root/source/task/run.py" "$root/source/task/config.json" 2>&1 | tee "$root/evaluation.log"
completion="$("$venv/bin/python" - "$root/output" "$JOBMAN_GEMMA_AIME_RUN_ID" <<'PY'
import json,os,sys
from pathlib import Path
from huggingface_hub import HfApi
root=Path(sys.argv[1]);run_id=sys.argv[2];token=os.environ['HF_TOKEN'];api=HfApi(token=token)
repo='dureduck/gemma-3-1b-pt-PostTraining9.8K-SFT-AIME2024-k1'
api.create_repo(repo_id=repo,repo_type='dataset',private=False,exist_ok=True)
commit=api.upload_folder(repo_id=repo,repo_type='dataset',folder_path=str(root),
                         path_in_repo='runs/'+run_id,
                         commit_message='AIME 2024 k=1 '+run_id)
value={'repo_id':repo,'repo_type':'dataset','revision':commit.oid,'private':False,
       'path':'runs/'+run_id,'transport':'direct-hugging-face','gcs_access':False}
print(json.dumps(value,sort_keys=True,separators=(',',':')))
PY
)"
write_marker SUCCEEDED "$completion"
trap - ERR
'''

PROBE = r'''import json,os,re,subprocess,time,urllib.request
from pathlib import Path
q=json.loads(ARG)
root=Path('/home/rebecca/jobman-gemma-aime24-k1')/(q.get('run_id') or 'preflight')
marker={}
if q.get('run_id') and (root/'runtime.json').is_file():
  try:marker=json.loads((root/'runtime.json').read_text())
  except Exception:marker={}
processes=[]
for p in Path('/proc').iterdir():
  if not p.name.isdecimal():continue
  try:env=(p/'environ').read_bytes().split(b'\0');state=(p/'stat').read_text().rsplit(')',1)[1].split()[0]
  except (OSError,UnicodeError,IndexError):continue
  if state!='Z' and any(v==b'JOBMAN_GEMMA_AIME_RUN_ID='+(q.get('run_id') or '').encode() for v in env):processes.append(int(p.name))
devices=sorted(str(p) for p in Path('/dev/vfio').glob('[0-9]*'))
holders=subprocess.run(['sudo','-n','fuser',*devices],capture_output=True,text=True) if devices else None
device_check_ok=holders is not None and holders.returncode in (0,1)
busy=not device_check_ok or holders.returncode==0
request=urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/name',headers={'Metadata-Flavor':'Google'})
instance_name=urllib.request.urlopen(request,timeout=5).read().decode()
state='RUNNING' if processes and device_check_ok else 'SUCCEEDED' if marker.get('state')=='SUCCEEDED' and not processes and device_check_ok else 'ABSENT' if not processes and not busy and device_check_ok else 'UNKNOWN'
print(json.dumps({'state':state,'observed_at':time.time(),'processes':processes,'device_count':len(devices),'device_check_ok':device_check_ok,'device_idle':device_check_ok and not busy and not processes,'instance_name':instance_name,'marker':marker},sort_keys=True,separators=(',',':')))
'''


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_token() -> Path:
    info = HF_TOKEN.lstat()
    if (HF_TOKEN.is_symlink() or not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) != 0o600 or not 0 < info.st_size <= 65536):
        raise RuntimeError("HF token fails exact owner/mode checks")
    return HF_TOKEN


def build_capsule(path: Path) -> str:
    files = {name: (REPO / name).read_bytes() for name in SOURCE_FILES}
    files["task/run.py"] = RUNNER.encode()
    config = {
        "stage_name": "aime2024-k1", "protocol": "gemma3-posttraining98k-aime2024-k1-v1",
        "model": MODEL_REPO, "model_revision": MODEL_REVISION,
        "tasks": ["aime:2024::olmo3:adapt"], "olmes_dir": "OLMES_DIR",
        "limit": None, "random_subsample_seed": 1234, "generation_seed": 0,
        "inference_top_p": 0.95, "inference_top_k": 50, "reasoning_parser": "",
        "axis_dims": [1, 8, 1, 1, 1], "max_model_len": 32768,
        "max_output_tokens": 16384, "max_num_seqs": 4, "max_num_batched_tokens": 512,
        "hbm_utilization": 0.85, "page_size": 128, "enable_prefix_caching": True,
        "attention_mechanism": "ragged_page_attention_v3", "save_raw_requests": True,
        "prediction_checkpoint_interval": None, "prediction_checkpoint_dir": None,
        "generation_shard_count": 1, "generation_shard_index": 0,
        "expected_resolved_tasks": 1, "expected_sample_count": 30,
        "expected_request_count": 30, "publish_output_dir": "OUTPUT_DIR",
        "local_output_dir": "OUTPUT_DIR", "run_id": "RUN_ID", "worker_id": 0,
    }
    files["task/config.template.json"] = json.dumps(config, sort_keys=True).encode()
    manifest = {"version": 1, "files": {name: _hash(data) for name, data in files.items()},
                "model_repo": MODEL_REPO, "model_revision": MODEL_REVISION,
                "olmes_revision": OLMES_REVISION, "gcs_access": False}
    manifest["manifest_sha256"] = _hash(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode())
    files["source-manifest.json"] = (json.dumps(manifest, sort_keys=True) + "\n").encode()
    with tarfile.open(path, "w:gz", format=tarfile.PAX_FORMAT) as archive:
        for name, data in sorted(files.items()):
            item = tarfile.TarInfo(name); item.size = len(data); item.mtime = 0; item.mode = 0o755 if name.endswith((".sh", "run.py")) else 0o644
            archive.addfile(item, io.BytesIO(data))
    return _hash(path.read_bytes())


def inventory(db):
    from sft_assignment_policy import effective_assignments
    routing = effective_assignments(db)
    snapshot = build_snapshot(db, load_registry(db.root / "control-board.yaml"))
    holds = {job["job_id"] for experiment in snapshot["experiments"] for job in experiment["jobs"] if job["role"] == "CAPACITY_REQUEST"}
    for experiment in snapshot["experiments"]:
        if experiment["experiment_id"] != EXPERIMENT or experiment["lifecycle"] != "ACTIVE":
            continue
        for resource in experiment["assigned_resources"]:
            if routing.get(resource["resource_id"], EXPERIMENT) != EXPERIMENT:
                continue
            queue = next(q for q in snapshot["queues"] if q["name"] == resource["queue"])
            row = dict(resource, experiment_id=EXPERIMENT, zone=queue["zone"], project=queue["project"],
                       capacity_hold=resource.get("job_id") in holds)
            if row["zone"] == "us-east5-b" and row["accelerator"] == "v6e-8":
                yield row


class Adapter:
    def __init__(self, db): self.db = db
    def cloud(self, resource):
        result = subprocess.run(["gcloud", "compute", "tpus", "tpu-vm", "describe", resource["tpu_name"],
            "--project=vision-mix", "--zone=" + resource["zone"], "--format=json"], capture_output=True, text=True, timeout=40)
        if result.returncode:
            node = f'projects/vision-mix/locations/{resource["zone"]}/nodes/{resource["tpu_name"]}'
            if "NOT_FOUND:" in result.stderr and node in result.stderr:return {"state":"NOT_FOUND","observed_at":time.time()}
            raise RuntimeError("fresh TPU describe failed: " + result.stderr[-600:])
        value=json.loads(result.stdout)
        if value.get("acceleratorType")!="v6e-8" or len(value.get("networkEndpoints") or [])!=1:raise RuntimeError("unexpected TPU topology")
        return {"state":value.get("state"),"observed_at":time.time()}
    def ssh(self, resource, command, timeout=90):
        result=subprocess.run(["gcloud","compute","tpus","tpu-vm","ssh",resource["tpu_name"],"--project=vision-mix","--zone="+resource["zone"],"--worker=0","--command="+command],capture_output=True,text=True,timeout=timeout)
        if result.returncode:raise RuntimeError("TPU command failed: "+result.stderr[-800:])
        return result.stdout
    def probe(self, resource, run=None):
        request={"run_id":run and run["run_id"]}
        source=PROBE.replace("ARG",repr(json.dumps(request)))
        value=json.loads(self.ssh(resource,"python3 -c "+shlex.quote(source)).strip().splitlines()[-1])
        if value.get("device_count")!=8 or value.get("device_check_ok") is not True or not re.fullmatch(r"[a-z0-9][a-z0-9-]{2,62}",str(value.get("instance_name",''))) or not 0<=time.time()-value.get("observed_at",0)<=120:raise RuntimeError("fresh exact v6e-8 probe failed")
        if run and value.get("marker") and (value["marker"].get("run_id")!=run["run_id"] or value["marker"].get("claim_token")!=run["claim_token"]):raise RuntimeError("runtime identity mismatch")
        return value
    def launch(self, resource, run):
        validate_token()
        preflight=self.probe(resource)
        if preflight["state"]!="ABSENT" or preflight["device_idle"] is not True:raise RuntimeError("fresh exact TPU probe is not idle before AIME staging")
        with tempfile.TemporaryDirectory(prefix="gemma-aime24-k1-") as temporary:
            capsule=Path(temporary)/"source.tar.gz";digest=build_capsule(capsule)
            remote=f"{REMOTE_BASE}/{run['run_id']}"; self.ssh(resource,"umask 077; mkdir -p "+shlex.quote(remote))
            for local,name in ((capsule,"source.tar.gz"),(HF_TOKEN,"hf-token")):
                result=subprocess.run(["gcloud","compute","tpus","tpu-vm","scp",str(local),resource["tpu_name"]+":"+remote+"/"+name,"--project=vision-mix","--zone="+resource["zone"],"--worker=0"],capture_output=True,text=True,timeout=90)
                if result.returncode:raise RuntimeError("TPU staging failed: "+result.stderr[-800:])
        config=json.loads((json.dumps({
            "stage_name":"aime2024-k1","protocol":"gemma3-posttraining98k-aime2024-k1-v1","model":MODEL_REPO,"model_revision":MODEL_REVISION,
            "tasks":["aime:2024::olmo3:adapt"],"olmes_dir":remote+"/source/eval/olmes","limit":None,"random_subsample_seed":1234,"generation_seed":0,
            "inference_top_p":0.95,"inference_top_k":50,"reasoning_parser":"","axis_dims":[1,8,1,1,1],"max_model_len":32768,"max_output_tokens":16384,
            "max_num_seqs":4,"max_num_batched_tokens":512,"hbm_utilization":0.85,"page_size":128,"enable_prefix_caching":True,
            "attention_mechanism":"ragged_page_attention_v3","save_raw_requests":True,"prediction_checkpoint_interval":None,"prediction_checkpoint_dir":None,
            "generation_shard_count":1,"generation_shard_index":0,"expected_resolved_tasks":1,"expected_sample_count":30,"expected_request_count":30,
            "publish_output_dir":remote+"/output","local_output_dir":remote+"/output","run_id":run["run_id"],"worker_id":0
        })))
        config_command="from pathlib import Path;Path("+repr(remote+"/source/task/config.json")+").write_text("+repr(json.dumps(config,sort_keys=True))+"+'\\n')"
        self.ssh(resource,"mkdir -p "+shlex.quote(remote+"/source/task")+"; tar -xzf "+shlex.quote(remote+"/source.tar.gz")+" -C "+shlex.quote(remote+"/source")+"; python3 -c "+shlex.quote(config_command)+"; chmod 600 "+shlex.quote(remote+"/hf-token"))
        env={"JOBMAN_GEMMA_AIME_RUN_ID":run["run_id"],"JOBMAN_GEMMA_AIME_CLAIM":run["claim_token"],"JOBMAN_GEMMA_AIME_TPU":resource["tpu_name"],"JOBMAN_GEMMA_AIME_INSTANCE":preflight["instance_name"],"JOBMAN_GEMMA_AIME_ZONE":resource["zone"],"JOBMAN_GEMMA_AIME_SOURCE":remote+"/source.tar.gz","JOBMAN_GEMMA_AIME_SOURCE_SHA":digest,"JOBMAN_GEMMA_AIME_TOKEN":remote+"/hf-token"}
        properties=" ".join("--setenv="+shlex.quote(k+"="+v) for k,v in env.items())
        unit="jobman-gemma-aime24-"+run["run_id"]
        command=f"setsid --fork systemd-run --user --scope --collect --unit={unit} {properties} bash {shlex.quote(remote+'/launch.sh')} >>{shlex.quote(remote+'/scope.log')} 2>&1 </dev/null"
        # launch.sh is added separately so its hash remains explicit.
        self.ssh(resource,"sudo loginctl enable-linger rebecca; test \"$(loginctl show-user rebecca --property=Linger --value)\" = yes; python3 -c "+shlex.quote("from pathlib import Path;Path("+repr(remote+"/launch.sh")+").write_text("+repr(LAUNCH)+")")+"; chmod 700 "+shlex.quote(remote+"/launch.sh")+"; "+command)
        observed=None
        for attempt in range(3):
            observed=self.probe(resource,run)
            if observed["state"]=="RUNNING":break
            if attempt<2:time.sleep(2)
        if observed is None or observed["state"]!="RUNNING":raise RuntimeError("AIME workload did not prove the exact claimed process RUNNING")
        return {"accepted":True,"source_sha256":digest,"observed_at":time.time()}


def tick(database, *, launch=False):
    store=ExternalRuns(database); database.register_experiment_shards(EXPERIMENT,[SHARD]); adapter=Adapter(database); diagnostics=[]
    history=[row for row in store.rows(EXPERIMENT) if row["shard_id"]==SHARD]
    active=[row for row in history if row["state"] in ACTIVE]
    for run in active:
        row={"experiment_id":EXPERIMENT,"resource_id":run["resource_id"],"tpu_name":run["tpu_name"],"run_id":run["run_id"],"adapter":ADAPTER}
        resource=next((r for r in inventory(database) if r["resource_id"]==run["resource_id"]),None)
        # A controller may deliberately move this task away from a TPU whose
        # runtime is unhealthy.  Keep observing the old claim by its immutable
        # recorded identity until ExternalRuns' loss fence releases the shard;
        # current assignment is required for launching, not for proving that
        # the previous exact process disappeared.
        if resource is None:
            resource={"resource_id":run["resource_id"],"tpu_name":run["tpu_name"],
                      "zone":run["zone"],"project":"vision-mix","accelerator":"v6e-8"}
        try:
            cloud=adapter.cloud(resource)
            if cloud["state"]=="NOT_FOUND":state="ABSENT"; detail="fresh exact TPU is absent"
            elif cloud["state"]!="READY":state="UNKNOWN"; detail="fresh TPU state is "+str(cloud["state"])
            else:
                observed=adapter.probe(resource,run); state=observed["state"]; detail=json.dumps(observed,sort_keys=True)
            output={}
            if state=="SUCCEEDED":
                completion=observed["marker"].get("completion",{})
                if completion.get("repo_id")!=RESULT_REPO or completion.get("private") is not False or not re.fullmatch(r"[0-9a-f]{40}",completion.get("revision",'')):raise RuntimeError("invalid public HF result receipt")
                output={"output_uri":f"https://huggingface.co/datasets/{RESULT_REPO}/tree/{completion['revision']}/{completion['path']}","output_checksum":hashlib.sha256(json.dumps(completion,sort_keys=True).encode()).hexdigest()}
            current=store.observe(run["claim_token"],state,detail=detail,now=time.time(),**output);row.update(status=current["state"],observed_at=time.time())
        except Exception as exc:
            store.observe(run["claim_token"],"UNKNOWN",detail="Gemma AIME observation uncertain: "+str(exc)[-1000:]);row.update(status="UNKNOWN",reason=str(exc)[-1000:],observed_at=time.time())
        diagnostics.append(row)
    if active:return diagnostics
    history=[row for row in store.rows(EXPERIMENT) if row["shard_id"]==SHARD]
    if history and history[-1]["state"]=="SUCCEEDED":return diagnostics
    owners={row["resource_id"] for row in store.rows() if row["state"] in ACTIVE}
    for resource in inventory(database):
        row={"experiment_id":EXPERIMENT,"resource_id":resource["resource_id"],"tpu_name":resource["tpu_name"],"adapter":ADAPTER,"observed_at":time.time()}
        try:
            if resource["resource_id"] in owners:raise RuntimeError("resource already has an external owner")
            if not resource.get("capacity_hold") or resource.get("job_status")!="RUNNING":raise RuntimeError("capacity hold is not running")
            cloud=adapter.cloud(resource)
            if cloud["state"]!="READY":raise RuntimeError("fresh exact TPU is not READY")
            probe=adapter.probe(resource)
            if probe["state"]!="ABSENT" or not probe["device_idle"]:raise RuntimeError("fresh exact TPU probe is not idle")
            if not launch:diagnostics.append({**row,"status":"ELIGIBLE"});break
            run=store.claim(EXPERIMENT,SHARD,resource["resource_id"],expected_tpu_name=resource["tpu_name"])
            adapter.launch(resource,run);diagnostics.append({**row,"status":"LAUNCHING","run_id":run["run_id"]});break
        except Exception as exc:diagnostics.append({**row,"status":"BLOCKED","reason":str(exc)[-1000:]})
    return diagnostics
