import subprocess,sys,os,json,time
from pathlib import Path
r=Path(__file__).parent
with (r/'recovery-attempt.log').open('a') as log:
 result=subprocess.run([sys.executable,str(r/'recover_capacity.py'),sys.argv[1]],stdout=log,stderr=subprocess.STDOUT)
s=json.loads((r/'monitor-state.json').read_text())
def save_state():
 p=r/'monitor-state.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(s,indent=2));t.replace(p)
if result.returncode==0:
 if s.pop('transient_staging_retries',None) is not None:save_state()
 os.execv(sys.executable,[sys.executable,str(r/'monitor.py')])
TRANSIENT_MARKERS=['identity lookup timed out','identity lookup connection failed','Metadata authentication timed out','ssh: connect to host','Connection timed out','Connection reset by peer','DEADLINE_EXCEEDED','UNAVAILABLE:','Temporary failure in name resolution']
MAX_TRANSIENT_RETRIES=3
def transient_staging_failure(log_tail):
 """A staging error that is expected to pass on retry (API/SSH timeouts during a
 preemption storm): 2026-09-22 such a failure was filed as STAGING_BLOCKED and idled an
 already-staged, healthy v5p-32 until someone re-queued it by hand."""
 return next((m for m in TRANSIENT_MARKERS if m in log_tail),None)
def target_lost(path):
 """The staging TPU vanished or went unhealthy: capacity loss, not a staging bug."""
 try:identity=json.loads(Path(path).read_text())['expected_identity']
 except Exception:return None
 p=subprocess.run(['gcloud','compute','tpus','tpu-vm','describe',identity['tpu_name'],'--project=vision-mix','--zone='+identity['zone'],'--format=json'],capture_output=True,text=True,timeout=60)
 if p.returncode:return 'NOT_FOUND' if 'NOT_FOUND' in p.stderr else None
 n=json.loads(p.stdout)
 return None if n.get('state')=='READY' and n.get('health')=='HEALTHY' else '%s/%s'%(n.get('state'),n.get('health'))
lost=target_lost(sys.argv[1]) if s.get('phase')=='STAGING_REPLACEMENT' else None
transient=None
if not lost and s.get('phase')=='STAGING_REPLACEMENT':
 tail=(r/'recovery-attempt.log').read_text(errors='replace')[-6000:] if (r/'recovery-attempt.log').exists() else ''
 marker=transient_staging_failure(tail);retries=int(s.get('transient_staging_retries') or 0)
 if marker and retries<MAX_TRANSIENT_RETRIES:
  s['transient_staging_retries']=retries+1;transient='transient staging error ('+marker+'), retry '+str(retries+1)+'/'+str(MAX_TRANSIENT_RETRIES)+'; target still READY'
if lost or transient:
 # Re-queue: the dispatcher retries on the next idle compatible TPU (a healthy target keeps its staging).
 s.setdefault('staging_interruptions',[]).append(dict(at=time.time(),target=sys.argv[1],cloud=lost or transient,log=str(r/'recovery-attempt.log')))
 s.update(phase='WAITING_FOR_JOBMAN_RECOVERY',reason=('Staging TPU lost during staging ('+lost+')' if lost else 'Staging interrupted: '+transient)+'; re-queued',at=time.time());save_state()
 from jobman.database import Database
 from jobman.external import ExternalRuns
 c=json.loads((r/'claim.json').read_text());store=ExternalRuns(Database());row=next(x for x in store.rows(c['experiment_id']) if x['run_id']==c['run_id'])
 if row['state'] in {'RUNNING','LAUNCHING','UNKNOWN'}:
  # Jobman fences a claim to LOST only after two absence observations >=30s apart; a single one
  # leaves it UNKNOWN and the dispatcher reports NO_LOST_PLACEMENT forever (seen 2026-09-22).
  detail=json.dumps(dict(phase='STAGING_INTERRUPTED',cloud=lost or transient))
  if store.observe(c['claim_token'],'ABSENT',detail=detail)['state']!='LOST':
   time.sleep(31);store.observe(c['claim_token'],'ABSENT',detail=detail)
elif s.get('phase')=='STAGING_REPLACEMENT':
 reason='Staging failed; inspect '+str(r/'recovery-attempt.log')
 s.update(phase='STAGING_BLOCKED',reason=reason,at=time.time());p=r/'monitor-state.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(s,indent=2));t.replace(p)
 from jobman.database import Database
 from jobman.external import ExternalRuns
 c=json.loads((r/'claim.json').read_text());store=ExternalRuns(Database());row=next(x for x in store.rows(c['experiment_id']) if x['run_id']==c['run_id'])
 if row['state'] in {'RUNNING','LAUNCHING','UNKNOWN'}:
  detail=json.loads(row.get('detail') or '{}');detail.update(phase='STAGING_BLOCKED',reason=reason);store.observe(c['claim_token'],'UNKNOWN',detail=json.dumps(detail))
raise SystemExit(result.returncode)
