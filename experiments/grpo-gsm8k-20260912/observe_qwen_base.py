"""Publish bounded worker-0 process/log evidence for the Qwen base GRPO run."""
import inspect
import json
import shlex
import subprocess
import time

from jobman.board_activity import publish_workload_observation
from jobman.database import Database
from jobman.external import ExternalRuns


EXPERIMENT = "qwen35-a3b-gsm8k-grpo-base-start-20260912-r1"
RESOURCE = "suspended-refresh-east5a-v5p128-x2-20260905-r1:1"
TPU = "rebecca-jobman-suspended-refresh-east5a-v5p128-x2-20260905-r1-2"
JOB_ID = "qwen35-grpo-base-start-v5p128-slice1-takeover-r1"
CONFIG = "rl_gsm8k_qwen3_5_35b_a3b_base_start.yml"


REMOTE = r'''
import json, os, re, subprocess, time
from pathlib import Path
root=Path('/home/rebecca/grpo-gsm8k-20260912')
job_id=JOB_ID
config=CONFIG
processes=[]
for entry in Path('/proc').iterdir():
    if not entry.name.isdecimal() or int(entry.name) == os.getpid():
        continue
    try:
        args=[value for value in entry.joinpath('cmdline').read_bytes().decode(errors='replace').split('\0') if value]
    except OSError:
        continue
    if any(job_id in value or config in value for value in args):
        trainer=any(value == 'maxtext.trainers.post_train.rl.train_rl' for value in args)
        processes.append({'pid':int(entry.name),'kind':'trainer' if trainer else 'preparing'})
devices=sorted(str(path) for path in Path('/dev/vfio').iterdir() if path.name.isdecimal())
if len(devices) != 4:
    device_pids=None
else:
    result=subprocess.run(['fuser',*devices],capture_output=True,text=True,timeout=10)
    if result.returncode == 1 and not result.stdout.strip() and not result.stderr.strip():
        device_pids=[]
    elif result.returncode == 0:
        device_pids=sorted(set(map(int,re.findall(r'\b[0-9]+\b',result.stdout))))
    else:
        device_pids=None
log_path=root/(job_id+'.worker-0.log')
try:
    with log_path.open('rb') as handle:
        handle.seek(0,2); handle.seek(max(0,handle.tell()-65536)); log=handle.read().decode(errors='replace')
except OSError:
    log=''
matches=[]
for pattern in (r'optimizer_step[=: ]+(\d+)',r'training step[=: ]+(\d+)',r'completed step[=: ]+(\d+)'):
    matches.extend(int(value) for value in re.findall(pattern,log,re.I))
completed=max(matches) if matches else None
active=bool(processes or device_pids)
observed=time.time()
if completed is not None and completed>0: phase='optimizer-progress-observed'
elif any(item['kind']=='trainer' for item in processes): phase='trainer-process-running-no-step-yet'
elif processes: phase='setup-process-running'
else: phase='no-matching-process'
print(json.dumps({'observed_at':observed,'phase':phase,'assigned_work_active':active,
    'processes':processes,'device_pids':device_pids,'progress':{'completed':completed,'total':233},
    'progress_observed_at':observed if completed is not None else None,'log_tail':log}))
'''


def main() -> None:
    database = Database()
    run = next(row for row in ExternalRuns(database).rows(EXPERIMENT)
               if row["resource_id"] == RESOURCE and row["state"] in {"LAUNCHING", "RUNNING", "UNKNOWN"})
    code = "JOB_ID=" + repr(JOB_ID) + "; CONFIG=" + repr(CONFIG) + "\n" + REMOTE
    result = subprocess.run([
        "gcloud", "compute", "tpus", "tpu-vm", "ssh", TPU,
        "--project=vision-mix", "--zone=us-east5-a", "--worker=0",
        "--command=sudo -n python3 -c " + shlex.quote(code),
    ], capture_output=True, text=True, timeout=65)
    if result.returncode:
        published = publish_workload_observation(
            database, run, database.resource_observation_identity(RESOURCE), state="UNKNOWN",
            detail={}, observed_at=None, error="Bounded worker-0 observer failed")
        raise RuntimeError(f"Observer transport failed; failure published={published}")
    observation = json.loads(result.stdout.strip().splitlines()[-1])
    published = publish_workload_observation(
        database, run, database.resource_observation_identity(RESOURCE),
        state="RUNNING" if observation["assigned_work_active"] else "UNKNOWN",
        detail=observation, observed_at=observation["observed_at"])
    print(json.dumps({"published": published, **{key: observation[key] for key in (
        "observed_at", "phase", "assigned_work_active", "processes", "device_pids", "progress")}},
        indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
