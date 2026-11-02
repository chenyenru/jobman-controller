#!/usr/bin/env python3
import fcntl, json, os, shlex, subprocess, time
from pathlib import Path
import yaml
from jobman.board import BoardRegistry, default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database
from jobman.external import ExternalRuns
from launch_qwen_pair import ROOT, atomic_text, sha256

PROJECT="vision-mix"; ZONE="us-east5-b"
TPU="rebecca-us-east5-v6e-8-machine-7"; RESOURCE="us-east5-v6e-8-machine:0"
QUEUE="us-east5-v6e-8-machine"
EXPERIMENT="gemma4-base-grpo-v6e8-memory-diagnostic-20260915"
JOB="gemma4-base-grpo-v6e8-tp2ep4-smoke-20260915"
CONFIG="rl_gsm8k_gemma4_26b_a4b_base_start.yml"
OUTPUT=f"gs://rebecca_east5/afterpretraining/grpo-gsm8k/smoke/{JOB}"
ACTIVE={"LAUNCHING","RUNNING","UNKNOWN"}
RECEIPT=ROOT/(JOB+"-launch.json")
def tracking(phase):
  return json.dumps({"phase":phase,"launch":"tracked-log-wrapper","framework":"maxtext-tunix-nonpathways","tracking":{"schema_version":1,"root":str(ROOT),"job_id":JOB,"config_name":CONFIG,"total_steps":1,"wandb_project":"gsm8k-grpo-maxtext-tunix","wandb_run_name":JOB}})

def run(args, capture=False, timeout=1200):
  return subprocess.run(args,check=True,text=True,capture_output=capture,timeout=timeout)
def ssh(command, capture=False):
  return run(["gcloud","compute","tpus","tpu-vm","ssh",TPU,f"--project={PROJECT}",f"--zone={ZONE}","--worker=0",f"--command={command}"],capture=capture)
def validate():
  if RECEIPT.exists(): raise RuntimeError("launch receipt exists; inspect instead of duplicating")
  required=[ROOT/"maxtext-cc79eb8b0172849875f9dd767946113dc9c40d28.tar.gz",ROOT/"external_entry.sh",ROOT/"run_nonpathways.sh",ROOT/"runtime_patch.py",ROOT/"tracked_entry.py",ROOT/"tpu_inference-0.0.0.post2.tar.gz",Path("/home/rebecca/.netrc")]
  if any(not p.is_file() or not p.stat().st_size for p in required): raise RuntimeError("pinned payload incomplete")
  meta=json.loads(run(["gcloud","storage","cat","gs://rebecca_east5/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-v5p16-a2/0/_CHECKPOINT_METADATA"],True,120).stdout)
  if not meta.get("item_handlers"): raise RuntimeError("base checkpoint is not committed")
  required.extend([ROOT/"memory_diagnostic.py", ROOT/"host_offload.py"])
  if any(not p.is_file() or not p.stat().st_size for p in required[-2:]): raise RuntimeError("memory diagnostic helper missing")
  guards=("gemma_v6e8_train_entry.py", "gemma_v6e32_train_entry.py", "gemma_kernel_contract.py",
          "gemma_direct_sync_guard.py", "gemma_safe_transfer.py", "memory_kind_transfer.py",
          "gemma_rollout_ownership.py", "gemma_smoke_parity.py")
  required.extend(ROOT/name for name in guards)
  if any(not p.is_file() or not p.stat().st_size for p in required): raise RuntimeError("guarded smoke payload incomplete")
  return required
def verify_idle():
  desc=run(["gcloud","compute","tpus","tpu-vm","describe",TPU,f"--project={PROJECT}",f"--zone={ZONE}","--format=json"],True,120)
  d=json.loads(desc.stdout)
  if d.get("state")!="READY" or d.get("health")!="HEALTHY" or d.get("acceleratorType")!="v6e-8": raise RuntimeError("TPU identity/readiness changed")
  cmd="set -eu; for d in /dev/vfio/{0,1,2,3,4,5,6,7}; do if sudo fuser \"$d\" >/dev/null 2>&1; then exit 2; else test $? -eq 1; fi; done; echo IDLE"
  if "IDLE" not in ssh("bash -lc "+shlex.quote(cmd),True).stdout: raise RuntimeError("device idle proof failed")
  return time.time()
def stage(files):
  ssh(f"mkdir -p {ROOT}")
  assets=Path("/home/rebecca/gemma4-26b-gsm8k-20260911/model-assets")
  model=[assets/n for n in ("config.json","generation_config.json","model.safetensors.index.json","processor_config.json","tokenizer.json","tokenizer_config.json")]
  run(["gcloud","compute","tpus","tpu-vm","scp",*[str(p) for p in files],f"{TPU}:{ROOT}/",f"--project={PROJECT}",f"--zone={ZONE}","--worker=0"],timeout=1200)
  ssh(f"mkdir -p {assets}")
  run(["gcloud","compute","tpus","tpu-vm","scp",*[str(p) for p in model],f"{TPU}:{assets}/",f"--project={PROJECT}",f"--zone={ZONE}","--worker=0"],timeout=1200)
  ssh(f"chmod 700 {ROOT}/external_entry.sh {ROOT}/run_nonpathways.sh {ROOT}/tracked_entry.py; test -s {assets}/tokenizer.json")
  ssh(f"set -eu; install -m 600 {ROOT}/.netrc /home/rebecca/.netrc")
  for p in files:
    expected=sha256(p)
    ssh(f"test \"$(sha256sum {ROOT}/{p.name} | cut -d' ' -f1)\" = {expected}")
def claim(observed):
  db=Database(); store=ExternalRuns(db)
  with (db.root/"external-inference-controller.lock").open("a") as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with request_lock(db.root):
      ident=db.resource_observation_identity(RESOURCE)
      if not ident or ident.get("tpu_name")!=TPU or ident.get("accelerator")!="v6e-8": raise RuntimeError("registry identity changed")
      if time.time()-observed>120: raise RuntimeError("idle evidence expired")
      if any(r["state"] in ACTIVE and (r["resource_id"]==RESOURCE or r["experiment_id"]==EXPERIMENT) for r in store.rows()): raise RuntimeError("resource or experiment already claimed")
      rp=default_registry_path(db); data=yaml.safe_load(rp.read_text())
      entry=next((e for e in data["experiments"] if e["id"]==EXPERIMENT),None)
      if entry is None:
        entry={"id":EXPERIMENT,"title":"Gemma 4 base v6e-8 one-step memory diagnostic","task_kind":"training","allowed_regions":["us-east5"],"artifact_buckets":{"us-east5":["rebecca_east5"]},"compatible_accelerators":["v6e-8"],"assigned_resource_ids":[RESOURCE],"priority":"normal"}
        data["experiments"].append(entry)
      entry["assigned_resource_ids"]=[RESOURCE]
      entry["compatible_accelerators"]=sorted(set(entry.get("compatible_accelerators",[]))|{"v6e-8"})
      BoardRegistry.model_validate(data)
      atomic_text(rp,yaml.safe_dump(data,sort_keys=False))
      db.register_experiment_shards(EXPERIMENT,["gsm8k-grpo"])
      saved=store.claim(EXPERIMENT,"gsm8k-grpo",RESOURCE,expected_tpu_name=TPU)
      store.observe(saved["claim_token"],"UNKNOWN",detail=tracking("LAUNCHING"))
      atomic_text(RECEIPT,json.dumps({"created_at":time.time(),"run_id":saved["run_id"],"resource":RESOURCE,"tpu":TPU,"job_id":JOB,"phase":"CLAIMED"})+"\n")
      return saved
def launch(saved):
  log=f"{ROOT}/{JOB}.worker-0.log"; status=f"{ROOT}/{JOB}.worker-0.status.json"; pid=f"{ROOT}/{JOB}.worker-0.pid"
  cmd=(f"nohup env TPU_NAME={TPU} TPU_ZONE={ZONE} TPU_WORKER_COUNT=1 TPU_ACCELERATOR=v6e-8 JOBMAN_QUEUE_NAME={QUEUE} JOB_ID={JOB} ATTEMPT=1 GRPO_WORKER=0 BUCKET_MOUNT=/home/rebecca/bucket GRPO_SMOKE_ONLY=1 WANDB_ENTITY=yec01764 WANDB_PROJECT=gsm8k-grpo-maxtext-tunix WANDB_MODE=online {ROOT}/tracked_entry.py --log {log} --status {status} --run-id {saved['run_id']} --job-id {JOB} --worker 0 --total-steps 1 --wandb-project gsm8k-grpo-maxtext-tunix --wandb-run-name {JOB} -- {ROOT}/external_entry.sh {TPU} {CONFIG} {JOB} {OUTPUT} 1 {QUEUE} 8 >/dev/null 2>&1 </dev/null & echo $! > {pid}")
  ssh("bash -lc "+shlex.quote(f"mkdir {ROOT}/{JOB}.launch-once; "+cmd)); time.sleep(5); ssh(f"test -s {pid} && kill -0 $(cat {pid})")
  ExternalRuns(Database()).observe(saved["claim_token"],"RUNNING",detail=tracking("PROCESS_STARTED"))
  atomic_text(RECEIPT,json.dumps({"created_at":time.time(),"run_id":saved["run_id"],"resource":RESOURCE,"tpu":TPU,"job_id":JOB},indent=2)+"\n")
  print(RECEIPT.read_text())
def main():
  files=validate(); observed=verify_idle(); stage(files); observed=verify_idle(); saved=claim(observed); launch(saved)
if __name__=="__main__": main()
