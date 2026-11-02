"""Bounded launch/recovery for the authorized one-update smoke in central slot 0.

Only definite cloud NOT_FOUND plus a fenced LOST claim allows replacement.
Runtime failures, an observed update, and ambiguous dispatch never auto-restart.
"""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import shlex
import sys
import time

import auto_gemma_v6e32_smoke as launch
from jobman.database import Database
from jobman.external import ExternalRuns
sys.path.insert(0,'/home/rebecca/controller/four-experiments-20260905')
from board_cloud_reader import ExactTpuReader

RESOURCE='us-central1-b-v6e32-two-20260914:0'
QUEUE='us-central1-b-v6e32-two-20260914'
CONFIG_HASH='23a31e543d5ab8a54d1958630316bd16afa580cd8c36edb1b60c6175de121e65'
JOB=launch.EXPERIMENT+'-central-r6'
TERMINAL={'NEEDS_ATTENTION','REVIEW_REQUIRED'}


def validate_scope(identity):
    if (not identity or identity.get('project')!='vision-mix'
            or identity.get('zone')!='us-central1-b' or identity.get('accelerator')!='v6e-32'
            or identity.get('queue_name')!=QUEUE or identity.get('config_hash')!=CONFIG_HASH
            or type(identity.get('generation')) is not int or identity['generation']<4):
        raise ValueError('Replacement is outside the authorized central slot/configuration')


def configure(identity):
    validate_scope(identity)
    launch.REGION='us-central1';launch.BUCKET='rebecca_central1'
    launch.EXACT_TARGET=(RESOURCE,identity['tpu_name'])
    launch.JOB=JOB
    launch.OUTPUT='gs://rebecca_central1/afterpretraining/grpo-gsm8k/smoke/'+JOB
    launch.MANIFEST=launch.ROOT/'central-v6e32-r6-validation/launch-manifest.json'


def source_absent(identity,reader):
    try:
        return False,reader.describe(identity)
    except ValueError as error:
        if str(error)=='Cloud TPU identity lookup HTTP 404: exact resource not found':
            return True,None
        raise


def decision(state,workers):
    if any(w.get('state')=='FAILED' for w in workers):
        return 'NEEDS_ATTENTION','A tracked worker failed; preserve evidence and fix before retry'
    if len(workers)==8 and all(w.get('state')=='SUCCEEDED' for w in workers):
        return 'REVIEW_REQUIRED','Workers exited successfully; inspect smoke results, generated text and rewards before declaring a pass'
    return 'DISPATCHED','Tracked attempt remains dispatched; worker phase and optimizer evidence are recorded separately'


def evidence(state,node):
    # Strict existing trust only after dispatch; never repair trust to inspect an owner.
    aliases=launch._known_host_aliases(node,8,launch.HOSTS)
    dest=launch.STATE_DIR/'attempts'/state['run_id'];dest.mkdir(parents=True,exist_ok=True)
    def read(worker):
        prefix=str(launch.ROOT/(JOB+f'.worker-{worker}'))
        paths={'status':prefix+'.status.json','log_tail':prefix+'.log'}
        for name in ('smoke-result.json','logprob-parity.jsonl','completions.jsonl','rewards.jsonl','resolved-trainer.json','runtime-provenance.json'):
            paths[name]=prefix+'.audit/'+name
        script='''import json, pathlib\npaths=PATHS\nout={}\nfor name,path in paths.items():\n p=pathlib.Path(path)\n if not p.is_file():continue\n limit=262144 if name=="log_tail" else 4194304\n with p.open("rb") as f:\n  if name=="log_tail":f.seek(max(0,p.stat().st_size-limit))\n  raw=f.read(limit+1)\n if len(raw)>limit:raise ValueError("Evidence exceeds bound: "+name)\n out[name]=raw.decode(errors="replace")\nprint(json.dumps(out))\n'''.replace('PATHS',repr(paths))
        result=json.loads(launch.remote(node,aliases,worker,'python3 -c '+shlex.quote(script),60))
        status=json.loads(result.get('status','{}'))
        if (status.get('run_id')!=state['run_id'] or status.get('job_id')!=JOB
                or status.get('worker')!=worker):
            raise ValueError('Tracked worker identity/status missing or mismatched: '+str(worker))
        for name,content in result.items():
            launch.atomic_text(dest/(f'worker-{worker}.'+name),content)
        if 'smoke-result.json' in result:
            smoke=json.loads(result['smoke-result.json'])
            if smoke.get('optimizer_step')==1:status['optimizer_step']=1
        return status
    with ThreadPoolExecutor(max_workers=8) as pool:
        workers=list(pool.map(read,range(8)))
    state['worker_evidence']=workers
    state['evidence_at']=time.time()
    state['wandb_urls']=sorted({w['wandb']['url'] for w in workers if w.get('wandb',{}).get('url')})
    state['measured_optimizer_step']=max((w.get('optimizer_step') or 0) for w in workers)
    return workers


def recover(state,db,reader):
    """Called under the same local controller lock as launch claims/dispatch."""
    runs=ExternalRuns(db)
    run=next((r for r in runs.rows(launch.EXPERIMENT) if r['run_id']==state['run_id']),None)
    if not run:raise ValueError('Tracked external run is missing; do not duplicate')
    absent,node=source_absent(state['identity'],reader)
    if not absent:
        if node.get('id')!=state['cloud_node_id'] or node.get('createTime')!=state['cloud_create_time']:
            raise ValueError('Physical identity changed without confirmed source absence')
        if run['state'] not in launch.ACTIVE:
            raise ValueError('External claim is inactive while its TPU still exists; ownership review required')
        if state['phase']=='DISPATCHED':
            workers=evidence(state,node)
            phase,reason=decision(state,workers)
            launch.save(state,phase,reason=reason)
        return 'wait' if state['phase'] in {'DISPATCHED',*TERMINAL} else 'resume'
    # Preserve progress even if one worker's evidence was saved before another
    # worker's transport failed and the aggregate status could not be updated.
    for worker in range(8):
        for suffix in ('status','smoke-result.json'):
            saved=launch.STATE_DIR/'attempts'/state['run_id']/f'worker-{worker}.{suffix}'
            if not saved.exists():continue
            value=json.loads(saved.read_text())
            if value.get('optimizer_step')==1:state['measured_optimizer_step']=1
            if value.get('state')=='FAILED':
                launch.save(state,'NEEDS_ATTENTION',reason='Saved worker failure requires diagnosis before any replacement retry')
                return 'wait'
    if state.get('measured_optimizer_step',0)>0:
        launch.save(state,'NEEDS_ATTENTION',reason='Capacity lost after an observed optimizer update; preserve/review progress, never restart at step zero')
        return 'wait'
    if run['state'] in launch.ACTIVE:
        run=runs.observe(run['claim_token'],'ABSENT',detail=launch.tracking(state,'EXACT_CLOUD_NOT_FOUND'))
    if run['state']!='LOST':
        launch.save(state,state['phase'],reason='Exact old TPU is absent; waiting for normal two-observation claim fencing')
        return 'wait'
    dest=launch.STATE_DIR/'attempts'/state['run_id'];dest.mkdir(parents=True,exist_ok=True)
    archive=dest/'retired-state.json'
    if not archive.exists():archive.write_text(json.dumps(state,indent=2)+'\n')
    retired=sorted(set(state.get('retired_run_ids',[])+[state['run_id']]))
    launch.save({},'WAITING_FOR_CAPACITY',retired_run_ids=retired,
        reason='Exact source TPU absent and prior claim fenced; authorized step-zero smoke remains pending on the same central slot')
    (launch.STATE_DIR/'dispatched').unlink(missing_ok=True)
    return 'recovered'


def main():
    launch.STATE_DIR.mkdir(parents=True,exist_ok=True)
    with (launch.STATE_DIR/'recovery.lock').open('a') as recovery_lock:
        try:fcntl.flock(recovery_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        try:
            db=Database()
            with (launch.STATE_DIR/'controller.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                state=launch.read_state()
                if state.get('phase') in TERMINAL:return
                identity=state.get('identity') if state.get('run_id') else db.resource_observation_identity(RESOURCE)
                if not identity:
                    launch.save(state,'WAITING_FOR_CAPACITY',reason='Authorized central slot has no observed placement');return
                configure(identity);launch.payload()
                if state.get('phase')=='DISPATCHING':
                    launch.save(state,'NEEDS_ATTENTION',reason='Interrupted dispatch; inspect exact attempt before any retry');return
                if state.get('run_id'):
                    action=recover(state,db,ExactTpuReader())
                    if action=='wait':return
                    if action=='recovered':
                        identity=db.resource_observation_identity(RESOURCE)
                        configure(identity)
            launch.main()
        except BlockingIOError:return
        except Exception as error:
            state=launch.read_state()
            launch.save(state,state.get('phase','WAITING_FOR_CAPACITY'),
                reason='Launch/recovery blocked: '+str(error)[:1000])

if __name__=='__main__':main()
