"""Observe all eight workers; never restart a TPU, process, or GRPO run."""
import json
import shlex
import subprocess
import time
from deploy import TPU,FLAGS,ROOT,ssh
from jobman.database import Database
from jobman.external import ExternalRuns

EXPERIMENT='qwen3vl-2b-grpo-20260904'
RESOURCE='refresh-failed-east5b-v6e32-x2-20260905-r1:1'
CODE=r'''
import json,os,re,socket,subprocess,time
from pathlib import Path
root=Path(ROOT)
assert subprocess.check_output(['findmnt','-T',str(root),'-n','-o','FSTYPE'],text=True).strip() in {'ext4','xfs','btrfs'}
def tail(path):
    try:
        with path.open('rb') as f:
            f.seek(0,2);f.seek(max(0,f.tell()-131072));return f.read().decode(errors='replace')
    except FileNotFoundError:return ''
processes=[]
entries=[]
for p in Path('/proc').iterdir():
    if not p.name.isdecimal():continue
    try:
        env=(p/'environ').read_bytes().decode().split('\0')
        args=(p/'cmdline').read_bytes().decode().split('\0')
        stat=(p/'stat').read_text().rsplit(')',1)[1].split()
    except (OSError,UnicodeError):continue
    if stat[0]=='Z' or 'GEO3K_DEPLOYMENT_TOKEN='+TOKEN not in env:continue
    if not any(a.endswith(('/pipeline.sh','/storage_preflight.py','/multihost_entry.py')) for a in args):continue
    processes.append({'pid':int(p.name),'start_ticks':stat[19]})
    entries.extend(a for a in args if a.endswith(('/storage_preflight.py','/multihost_entry.py')))
pipeline=tail(root/'east5-pipeline.log')
phases=re.findall(r'^GEO3K_PHASE=(\S+)',pipeline,re.M)
phase=phases[-1] if phases else 'launching'
stage_log={'storage-preflight':'east5-storage-preflight.log','training-validation':'east5-training-validation.log',
           'restore-validation':'east5-restore-validation.log','production':'east5-production.log'}.get(phase)
stage=tail(root/stage_log) if stage_log else ''
traceback=stage.rsplit('Traceback (most recent call last):',1)[-1] if 'Traceback (most recent call last):' in stage else ''
failed_entry=any('File "'+entry+'",' in traceback for entry in entries)
production=tail(root/'east5-production.log')
updates=re.findall(r'optimizer_step=(\d+) loss=',production)
receipt=None
if socket.gethostname().endswith('-w-0'):
    path=root/'shared/latest-durable-checkpoint.json'
    try:receipt=json.loads(path.read_text())
    except FileNotFoundError:pass
print('GEO3K_OBSERVATION='+json.dumps({'host':socket.gethostname(),'phase':phase,'processes':processes,
    'failed_entry':failed_entry,
    'optimizer_updates':int(updates[-1]) if updates else 0,'complete':'GEO3K_PRODUCTION_COMPLETE' in pipeline,
    'receipt':receipt,'observed_at':time.time()}))
'''


def main():
    db=Database();store=ExternalRuns(db)
    active=[r for r in store.rows(EXPERIMENT) if r['state'] in {'LAUNCHING','RUNNING','UNKNOWN'} and r['resource_id']==RESOURCE]
    if not active:return
    run=active[-1]
    try:
        info=json.loads(subprocess.check_output(['gcloud','compute','tpus','tpu-vm','describe',TPU,*FLAGS,'--format=json'],text=True))
        if info['state']!='READY':raise RuntimeError('TPU state '+info['state'])
        db.record_resource_observation(RESOURCE,vm_state=info['state'],queued_resource_state='UNKNOWN',observed_at=time.time())
        result=ssh('python3 -c '+shlex.quote(f'ROOT={ROOT!r};TOKEN={run["claim_token"]!r}\n'+CODE),capture_output=True,text=True)
        reports=[json.loads(line.split('=',1)[1]) for line in result.stdout.splitlines() if line.startswith('GEO3K_OBSERVATION=')]
        if len(reports)!=8 or len({r['host'] for r in reports})!=8:raise RuntimeError('Incomplete worker observations')
        order={'launching':0,'storage-preflight':1,'training-validation':2,'restore-validation':3,'production':4}
        phase=min((r['phase'] for r in reports),key=lambda p:order[p])
        updates=min(r['optimizer_updates'] for r in reports) if phase=='production' else 0
        live=all(r['processes'] and not r['failed_entry'] for r in reports)
        receipt=next((r['receipt'] for r in reports if r['receipt']),None)
        if all(r['complete'] for r in reports) and receipt and receipt['step']==248 and receipt['region']=='us-east5' and '/production/' in receipt['object']:
            store.observe(run['claim_token'],'SUCCEEDED',output_uri='gs://'+receipt['bucket']+'/'+receipt['object'],output_checksum=receipt['sha256'])
            db.set_experiment_lifecycle(EXPERIMENT,'COMPLETED',note='All eight GRPO workers completed; full checkpoint 248 durably archived in us-east5.')
            phase='completed';updates=248
        else:
            store.observe(run['claim_token'],'RUNNING' if live else 'UNKNOWN',detail=json.dumps(reports))
            if not live:phase='needs-attention-'+phase
        db.record_workload_heartbeat(EXPERIMENT,job_id=None,phase=phase,completed_units=updates,total_units=248,
            observed_at=min(r['observed_at'] for r in reports),detail='Eight fresh worker observations on '+TPU+'; validation progress is not production progress.')
        print(json.dumps({'phase':phase,'optimizer_updates':updates,'all_workers_live':live,'run_id':run['run_id']}),flush=True)
    except Exception as exc:
        store.observe(run['claim_token'],'UNKNOWN',detail=str(exc)[:2000])
        print('GEO3K_OBSERVATION_FAILED '+str(exc),flush=True)


if __name__=='__main__':main()
