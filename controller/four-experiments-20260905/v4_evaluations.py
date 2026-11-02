"""Explicit, separately tracked central2 replicas; no TPU lifecycle or GCS."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time
from prefetch_v4 import TARGETS
from validate_olmo_v4 import ADAPT
from jobman.database import Database
from jobman.external import ExternalRuns

HERE=Path(__file__).parent
ROOT='/home/rebecca/four-experiments-20260905/olmo'
ZONE='us-central2-b'
SHARD='seed-0-v4-replica'

HEADER=r'''
import fcntl,os,sys,time
from pathlib import Path
STEP=int(sys.argv[1]);REVISION=sys.argv[2];TOKEN=sys.argv[3];DEADLINE=float(sys.argv[4])
assert STEP in (20,40) and len(TOKEN)==32 and time.time()<=DEADLINE
root=Path('/home/rebecca/four-experiments-20260905/olmo')/f'step-{STEP}'
held=(root/'v4-replica.lock').open('a');fcntl.flock(held,fcntl.LOCK_EX|fcntl.LOCK_NB)
os.environ['JOBMAN_V4_REPLICA_TOKEN']=TOKEN
'''
PREFIX=ADAPT.split('original_config=base._config\n',1)[0]
BODY=r'''
work=root/'v4-replica-20260905'
original_config=base._config
def full_config(args):
    c=original_config(args)
    assert c['axis_dims']==[4,1,1,1,1] and c['generation_seed']==0 and c['limit'] is None
    c.update(prediction_checkpoint_interval=8,
             run_id=f'olmo3-step{STEP}-aime2225-seed0-v4-replica-20260905')
    return c
base._config=full_config
original_install=base._install_minimal_olmes_surface
def install(olmes):
    original_install(olmes)
    from eval import engine
    assert engine._is_olmo3_model(str(ns['runtime_model']))
    assert tuple(engine._effective_extra_eos_token_ids({'model':str(ns['runtime_model'])}))==(100257,100265)
base._install_minimal_olmes_surface=install
original_validate=base._validate_final_output
def validate(c):
    result=original_validate(c)
    result.update(run_kind='hardware-replica',accelerator='v4-8',zone='us-central2-b',
                  canonical_progress=False,external_claim_token=TOKEN)
    (Path(c['local_output_dir'])/'protocol-manifest.json').write_text(json.dumps(result,sort_keys=True))
    return result
base._validate_final_output=validate
sys.argv=['v4-replica','finalize','--seed','0','--shard-index','0','--work',str(work),
    '--repo-root',str(source.parent/'code'/'repo'),'--olmes-dir',str(source.parent/'code'/'olmes'),
    '--model-path',str(ns['runtime_model'])]
print('V4_FULL_EVALUATION_START step='+str(STEP)+' seed=0 requests=3840 canonical_progress=false',flush=True)
raise SystemExit(base.main())
'''
RUNNER=HEADER+PREFIX+BODY

def ssh(tpu,command,**kw):
    return subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',tpu,'--project=vision-mix',
        '--zone='+ZONE,'--worker=0','--command='+command],check=True,**kw)

def resource(step):return 'qwen3vl-visualprobe-v4x5-track-20260902:'+('0' if step==20 else '3')
def experiment(step):return f'olmo3-posttraining8k-step{step}-aime2022-2025-seed0-20260905'

def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--launch',action='store_true');args=parser.parse_args()
    digest=hashlib.sha256(RUNNER.encode()).hexdigest()
    directory=HERE/'v4-evaluations';directory.mkdir(exist_ok=True)
    path=directory/('runner-'+digest+'.py')
    if path.exists():assert path.read_text()==RUNNER
    else:
        with path.open('x') as f:f.write(RUNNER)
    db=Database();store=ExternalRuns(db)
    for tpu,step,revision in TARGETS:
        info=json.loads(subprocess.check_output(['gcloud','compute','tpus','tpu-vm','describe',tpu,
            '--project=vision-mix','--zone='+ZONE,'--format=json'],text=True))
        assert info['state']=='READY' and info['acceleratorType']=='v4-8' and len(info['networkEndpoints'])==1
        db.record_resource_observation(resource(step),vm_state='READY',queued_resource_state='UNKNOWN',observed_at=time.time())
        work=f'{ROOT}/step-{step}/v4-replica-20260905'
        guard=f'''
import fcntl,json,subprocess
from pathlib import Path
root=Path({ROOT!r})/f'step-{step}'
assert subprocess.check_output(['findmnt','-T',str(root),'-n','-o','FSTYPE'],text=True).strip() in {{'ext4','xfs','btrfs'}}
m=json.loads((root/'model-manifest.json').read_text());assert m['verified'] and m['revision']=={revision!r} and m['checkpoint_step']=={step}
for path in (Path((root/'model-path').read_text().strip()),Path('/home/rebecca/olmo3-step118-aime2225-v4-20260904/code')):
    assert subprocess.check_output(['findmnt','-T',str(path),'-n','-o','FSTYPE'],text=True).strip() in {{'ext4','xfs','btrfs'}}
devices=[str(p) for p in Path('/dev').iterdir() if p.name.startswith('accel')]
assert len(devices)==4
r=subprocess.run(['sudo','-n','fuser',*devices],capture_output=True,text=True)
assert r.returncode==1 and not r.stdout.strip() and not r.stderr.strip(),'TPU occupied; no process stopped'
held=(root/'v4-replica.lock').open('a');fcntl.flock(held,fcntl.LOCK_EX|fcntl.LOCK_NB)
Path({work!r}).mkdir(exist_ok=True)
'''
        ssh(tpu,'python3 -c '+shlex.quote(guard))
        subprocess.run(['gcloud','compute','tpus','tpu-vm','scp',str(path),tpu+':'+work+'/'+path.name,
            '--project=vision-mix','--zone='+ZONE,'--worker=0'],check=True)
        if not args.launch:
            print(json.dumps({'step':step,'tpu':tpu,'prepared_runner':work+'/'+path.name}),flush=True);continue
        assert not any(r['shard_id']==SHARD and r['state'] in {'LAUNCHING','RUNNING','UNKNOWN'} for r in store.rows(experiment(step)))
        db.register_experiment_shards(experiment(step),[SHARD])
        run=store.claim(experiment(step),SHARD,resource(step),expected_tpu_name=tpu)
        command=(f'nohup env JOBMAN_V4_REPLICA_TOKEN={run["claim_token"]} '
            '/home/rebecca/.venvs/posttraining8k-sft/bin/python -u '+shlex.quote(work+'/'+path.name)
            +f' {step} {revision} {run["claim_token"]} {run["created_at"]+300}'
            +f' >>{work}/evaluation.log 2>&1 </dev/null & echo EVALUATOR_PID=$!')
        ssh(tpu,command)
        print(json.dumps({'step':step,'tpu':tpu,'run_id':run['run_id'],'log':work+'/evaluation.log'}),flush=True)

if __name__=='__main__':main()
