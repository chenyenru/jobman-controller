"""Launch one guarded pipeline on every verified worker, preserving occupants."""
import hashlib
import argparse
import json
from pathlib import Path
import shlex
import subprocess
from deploy import TPU,FLAGS,ROOT,HERE,ssh
from jobman.database import Database
from jobman.external import ExternalRuns


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume-claim',help='Explicitly retry an inspected, idle deployment under its existing claim')
    args=parser.parse_args()
    info=json.loads(subprocess.check_output(['gcloud','compute','tpus','tpu-vm','describe',TPU,*FLAGS,'--format=json'],text=True))
    assert info['state']=='READY' and info['acceleratorType']=='v6e-32' and len(info['networkEndpoints'])==8
    server=info['networkEndpoints'][0]['ipAddress']
    source=(HERE/'multihost_entry.py').read_bytes()
    files=[HERE/'pipeline.sh',HERE/'multihost_entry.py',HERE/'storage_preflight.py',HERE.parent/'checkpoint_archive.py']
    version=hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest()
    entry=ROOT+'/launch-'+version
    guard=f'''
import json,subprocess,urllib.request
from pathlib import Path
root=Path({ROOT!r})
req=urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={{'Metadata-Flavor':'Google'}})
assert urllib.request.urlopen(req,timeout=10).read().decode().endswith('/us-east5-b')
assert (root/'east5-source-path').is_file()
assert (root/'public-artifacts.json').is_file()
assert json.loads((root/'public-artifacts.json').read_text())['public_artifacts_prepared'] is True
for index in range(1,8):assert (root/'shared'/f'worker-{{index}}.ready').is_file()
devices=[str(p) for p in Path('/dev/vfio').iterdir() if p.name.isdecimal()]
assert len(devices)==4
r=subprocess.run(['sudo','-n','fuser',*devices],capture_output=True,text=True)
assert r.returncode==1 and not r.stdout.strip() and not r.stderr.strip(), 'TPU occupied'
import fcntl
with (root/'east5-training.lock').open('a') as held:fcntl.flock(held,fcntl.LOCK_EX|fcntl.LOCK_NB)
'''
    ssh('python3 -c '+shlex.quote(guard))
    ssh('mkdir -p '+shlex.quote(entry))
    subprocess.run(['gcloud','compute','tpus','tpu-vm','scp',*[str(p) for p in files],
                    TPU+':'+entry+'/',*FLAGS,'--worker=all'],check=True)
    database=Database()
    store=ExternalRuns(database)
    experiment='qwen3vl-2b-grpo-20260904'
    active=[r for r in store.rows(experiment) if r['state'] in {'LAUNCHING','RUNNING','UNKNOWN'}]
    if args.resume_claim:
        if len(active)!=1 or active[0]['claim_token']!=args.resume_claim or active[0]['tpu_name']!=TPU:
            raise RuntimeError('Retry claim does not match the sole active deployment')
        run=active[0]
    else:
        if active:raise RuntimeError('Existing external run must be inspected before another launch')
        database.register_experiment_shards(experiment,['geo3k-15epochs-seed0'])
        run=store.claim(experiment,'geo3k-15epochs-seed0','refresh-failed-east5b-v6e32-x2-20260905-r1:1',expected_tpu_name=TPU)
    database.record_workload_heartbeat(experiment,job_id=None,phase='distributed-validation-launching',
        completed_units=0,total_units=248,detail='Eight-host Geo3K pipeline: storage roundtrip, bounded optimizer/restore validation, then full production.')
    for worker in range(8):
        # Unique launch directory prevents a running shell from seeing edits.
        command=f'nohup bash {shlex.quote(entry+"/pipeline.sh")} {worker} {shlex.quote(entry)} {server} {run["claim_token"]} >>{ROOT}/east5-pipeline.log 2>&1 </dev/null & echo PIPELINE_PID=$!'
        ssh(command,worker=worker)
    print(json.dumps({'tpu':TPU,'run_id':run['run_id'],'entry':entry,'pipeline_log':ROOT+'/east5-pipeline.log','workers':8}),flush=True)


if __name__=='__main__':main()
