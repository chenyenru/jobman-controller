"""Few-step smoke of the fp32 master-weight recipe on a user-designated v5p-64.

Reuses the production controller's staging and per-worker launch code verbatim (text slices of
../stopturn4096-fp32-v5p64-20261001/controller.py) but makes no Jobman claim, never provisions,
and stops the worker units once the step-5 checkpoint has committed (min worker step >= STOP_AFTER).

What it establishes, in order:
  1. restore of the bf16 base checkpoint into fp32 params (GRPO_PRECISION_CENSUS / resolved-precision.json)
  2. vLLM engine + KV cache bf16 with fp32 actor (resolved-kernel-contract.json)
  3. fp32 -> bf16 weight sync executes (first generation after step 1)
  4. HBM headroom at 4096 tokens with fp32 optimizer state (no RESOURCE_EXHAUSTED)
  5. fp32 full-state checkpoint save (step 5)
Usage: smoke_launch.py [--node zhuangl-v5p-64 --zone us-central1-a] [--observe-only]
"""
import argparse,json,os,secrets,subprocess,sys,time,shlex,hashlib,tarfile,netrc,concurrent.futures
from pathlib import Path
P=Path(__file__).resolve().parent;G=P.parent
PROD=G/'stopturn4096-fp32-v5p64-20261001'/'controller.py'
sys.path.insert(0,str(P));sys.path.insert(0,'/home/rebecca/repo/jobman')
from jobman.board_probe import _known_host_aliases
import layouts
PLAN=json.loads((P/'plan.json').read_text())
STOP_AFTER=PLAN['smoke']['stop_after_step']
STATE_PATH=P/'smoke-state.json'

def _slice(src,start,end):
    return src[src.index(start):src.index(end)]
_src=PROD.read_text()
# trust/ssh/remote/parallel/idle/bundle/stage exactly as production uses them.
_block=_slice(_src,'def trust(n):','def launch(n,rid):')
# This host's ~/.netrc already carries a different W&B key; do not assert on or rewrite it. The
# controller's key goes into the worker units' environment (WANDB_API_KEY overrides netrc).
_block=_block.replace("remote(n,w,code,dict(login=auth[0],password=auth[2]));","")
exec(_block,globals())
_bundle=bundle
def bundle():
    # Ship the diagnostic and the two saved microbatches alongside the production bundle.
    dest=_bundle()
    with tarfile.open(dest,'a') as t:
        for name in ['diag_ref_logps.py','prepared/f96081e4e232-0.json','prepared/f96081e4e232-1.json']:
            t.add(P/name,arcname=str((P/name).relative_to('/home/rebecca')))
    return dest
LAUNCH_CODE=_slice(_src,'code="""import json,sys,pathlib,subprocess,glob,hashlib','receipts=parallel(').split('code=',1)[1].strip()
LAUNCH_CODE=json.loads(json.dumps(eval(LAUNCH_CODE)))  # the triple-quoted literal
OBSERVE_CODE=eval(_slice(_src,'code="""import pathlib,json,sys,subprocess','return parallel(lambda w:remote(a[').split('code=',1)[1].strip())

def atomic(p,v):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2,default=str));t.replace(p)
def log(msg):
    print(time.strftime('%H:%M:%S')+' '+msg,flush=True)
def describe(name,zone):
    p=subprocess.run(['gcloud','compute','tpus','tpu-vm','describe',name,'--project=vision-mix','--zone='+zone,'--format=json'],capture_output=True,text=True,timeout=60)
    if p.returncode:raise RuntimeError(p.stderr[-800:])
    n=json.loads(p.stdout);assert n['acceleratorType']=='v5p-64' and len(n['networkEndpoints'])==8 and n['state']=='READY',n.get('state')
    return n

def launch(n):
    resolved=layouts.apply(PLAN,n['acceleratorType'])
    assert resolved['env']['TPU_ZONE']==n['name'].split('/')[3]
    for arg in resolved['command']:
        if 'gs://' in arg:assert 'rebecca_central1' in arg,arg
    trust(n);evidence=idle(n)
    if not all(x['idle'] for x in evidence):raise SystemExit('Node not idle on every host: '+json.dumps(evidence))
    log('all 8 hosts idle; staging bundle')
    staged=stage(n,resolved);log('staged: '+json.dumps(staged[0]['verification']))
    run=secrets.token_hex(16)
    key=netrc.netrc('/home/rebecca/.netrc').authenticators('api.wandb.ai')[2]
    unit_plan=dict(resolved,env=dict(resolved['env'],WANDB_API_KEY=key))   # unit env only; never written to disk
    receipts=parallel(lambda w:remote(n,w,LAUNCH_CODE,dict(plan=unit_plan,root=str(P),worker=w,name=n['name'].split('/')[-1],run=run)))
    state=dict(run_id=run,node=dict(name=n['name'],id=n['id'],acceleratorType=n['acceleratorType'],networkEndpoints=n['networkEndpoints']),
               started_at=time.time(),resolved_plan=resolved,workers=receipts,released=False,phase='STAGING_RUNTIME')
    atomic(STATE_PATH,state);log('units started: '+', '.join(r['unit'] for r in receipts));return state

def observe(state):
    n=state['node']
    return parallel(lambda w:remote(n,w,OBSERVE_CODE,dict(root=str(P),worker=w,job=PLAN['job_id'],run=state['run_id'])))

def release(state):
    code="import pathlib,json,sys;q=json.load(sys.stdin);p=pathlib.Path(q['path']);t=p.with_suffix('.tmp');t.write_text(json.dumps({'run_id':q['run_id']}));t.replace(p);print('{}')"
    parallel(lambda w:remote(state['node'],w,code,dict(path=str(P/('start-'+state['run_id']+'.json')),run_id=state['run_id'])))
    state['released']=True;atomic(STATE_PATH,state);log('released all 8 workers into the production command')

def stop_units(state):
    # systemctl stop blocks until the training process exits, which can exceed an SSH timeout
    # with 32 chips mid-step; stop without blocking, poll, then SIGKILL stragglers.
    def one(w):
        unit='gemma-rlvr32-'+state['run_id'][:12]+'-w'+str(w)
        subprocess.run(ssh(state['node'],w)+['sudo -n systemctl stop --no-block '+unit],capture_output=True,text=True,timeout=60)
        for _ in range(30):
            p=subprocess.run(ssh(state['node'],w)+['systemctl is-active '+unit],capture_output=True,text=True,timeout=60)
            if p.stdout.strip()!='active':return p.stdout.strip()
            time.sleep(10)
        subprocess.run(ssh(state['node'],w)+['sudo -n systemctl kill -s KILL '+unit],capture_output=True,text=True,timeout=60)
        return 'killed'
    return parallel(one)

def fetch_audit(state):
    d=P/'smoke-audit';d.mkdir(exist_ok=True)
    for name in ['resolved-precision.json','resolved-kernel-contract.json','runtime-provenance.json','resolved-vllm-adapter.json','production-progress.json']:
        src=P/(PLAN['job_id']+'.worker-0.audit')/name
        p=subprocess.run(ssh(state['node'],0)+['cat '+shlex.quote(str(src))],capture_output=True,text=True,timeout=60)
        if p.returncode==0:(d/name).write_text(p.stdout)
    for w in range(8):
        # worker 0 complete (it carries the restore, provenance and step metrics); peers tail only
        fetch='cat ' if w==0 else 'tail -c 400000 '
        p=subprocess.run(ssh(state['node'],w)+[fetch+shlex.quote(str(P/(PLAN['job_id']+'.worker-%d.log'%w)))],capture_output=True,text=True,timeout=600)
        (d/('worker-%d.log'%w)).write_text(p.stdout if p.returncode==0 else 'FETCH FAILED '+p.stderr[-500:])
    return str(d)

MARKERS=('DIAG_','GRPO_PRECISION_CENSUS','GEMMA_V6E32_RESOLVED_CONFIG_PASSED','GRPO_SPLIT_OPTIMIZER_UPDATE_COMPLETE','RESOURCE_EXHAUSTED','Traceback','Error','GRPO_PHASE=')
def watch(state):
    seen=set();last=None
    while True:
        try:workers=observe(state)
        except Exception as exc:
            log('observe failed: '+str(exc)[:300]);time.sleep(60);continue
        ready=all(w.get('ready') and w['ready'].get('run_id')==state['run_id'] for w in workers)
        if ready and not state['released']:release(state)
        steps=[int((w.get('progress') or {}).get('optimizer_step',0)) for w in workers];step=min(steps)
        active=[w['active'] for w in workers];codes=[(w.get('status') or {}).get('exit_code') for w in workers]
        # grep worker 0's log for the markers that answer the smoke's questions
        p=subprocess.run(ssh(state['node'],0)+['grep -aoE '+shlex.quote('|'.join(m+'.{0,300}' for m in MARKERS))+' '+shlex.quote(str(P/(PLAN['job_id']+'.worker-0.log')))+' | tail -40'],capture_output=True,text=True,timeout=60)
        for line in p.stdout.splitlines():
            key=line[:200]
            if key not in seen:seen.add(key);log('w0: '+line[:300])
        cur=(step,tuple(active),tuple(codes))
        if cur!=last:log(f'min step {step} steps={steps} active={active} exit={codes}');last=cur
        state.update(phase='TRAINING' if step else ('INITIALIZING' if state['released'] else 'STAGING_RUNTIME'),optimizer_step=step,workers_latest=workers,observed_at=time.time());atomic(STATE_PATH,state)
        if step>=STOP_AFTER:
            log(f'min step {step} >= {STOP_AFTER}: stopping units');rc=stop_units(state);log('stop rc '+str(rc))
            state.update(phase='SMOKE_COMPLETE',audit=fetch_audit(state));atomic(STATE_PATH,state);log('audit copied to '+state['audit']);return 0
        if any(not a for a in active):
            log('a worker exited: codes '+str(codes)+'; stopping peers');stop_units(state)
            state.update(phase='SMOKE_FAILED',audit=fetch_audit(state));atomic(STATE_PATH,state);log('logs copied to '+state['audit']);return 1
        time.sleep(60)

def fetch_prepared(state,count=2):
    """Copy worker 0's first prepared microbatches (advantages, old/reference logprobs) for offline diagnosis."""
    d=P/'smoke-audit'/'prepared';d.mkdir(parents=True,exist_ok=True)
    base=P/'intermediate-cache'/'worker-0'/'prepared'
    listing=subprocess.run(ssh(state['node'],0)+['ls '+shlex.quote(str(base))],capture_output=True,text=True,timeout=60).stdout.split()
    log('prepared dirs on worker 0: '+str(listing))
    for run in listing:
        for i in range(count):
            p=subprocess.run(ssh(state['node'],0)+['cat '+shlex.quote(str(base/run/(str(i)+'.json')))],capture_output=True,text=True,timeout=600)
            if p.returncode==0:(d/(run[:12]+'-'+str(i)+'.json')).write_text(p.stdout);log('fetched %s/%d.json (%d bytes)'%(run[:12],i,len(p.stdout)))
    return str(d)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--node',default='zhuangl-v5p-64');ap.add_argument('--zone',default='us-central1-a');ap.add_argument('--observe-only',action='store_true');ap.add_argument('--fetch-prepared',action='store_true')
    a=ap.parse_args()
    if a.fetch_prepared:
        state=json.loads(STATE_PATH.read_text());log('prepared batches copied to '+fetch_prepared(state));return
    if a.observe_only or STATE_PATH.exists() and json.loads(STATE_PATH.read_text()).get('phase') not in (None,'SMOKE_COMPLETE','SMOKE_FAILED'):
        state=json.loads(STATE_PATH.read_text());log('resuming watch of run '+state['run_id'])
    else:
        n=describe(a.node,a.zone);log('node %s id=%s READY'%(n['name'].split('/')[-1],n['id']))
        state=launch(n)
    sys.exit(watch(state))
if __name__=='__main__':main()
