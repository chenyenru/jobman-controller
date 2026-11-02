from ops import *
from jobman.external import ExternalRuns
from datetime import datetime,timezone
code="import pathlib,json;r=pathlib.Path("+repr(str(ROOT))+");print((r/'latest-committed.json').read_text())"
latest=json.loads(ssh('python3 -c '+shlex.quote(code)));assert latest['step']>=26 and latest['update']['parameter_delta_norm']>0
(ROOT/'verified-progress.json').write_text(json.dumps(latest,indent=2))
store=ExternalRuns(Database());claim=json.loads((ROOT/'claim.json').read_text());row=next(r for r in store.rows(EID) if r['run_id']==claim['run_id']);detail=json.loads(row.get('detail') or '{}')
for k in ['recovery_blocker','prepared_fix','prepared_fix_path','prepared_fix_sha256']:detail.pop(k,None)
detail.update(phase='TRAINING',last_durable_optimizer_step=latest['step'],recovery_failures_without_progress=0,memory_fix='Fused Adam/weight application with donated consumed buffers; validated on TPU by step26 and durable checkpoint',restore_verified=True,restore_verified_checkpoint_step=25,progress_observed_at=latest['at'])
store.observe(claim['claim_token'],'RUNNING',detail=json.dumps(detail))
path=ROOT/'monitor-state.json';state=json.loads(path.read_text())
for k in ['reason','diagnostic','prepared_fix']:state.pop(k,None)
state['applied_memory_fix']=detail['memory_fix'];path.write_text(json.dumps(state,indent=2))
print(json.dumps({'durable_step':latest['step'],'at_utc':datetime.fromtimestamp(latest['at'],timezone.utc).isoformat(),'gradient_norm':latest['update']['gradient_norm'],'parameter_delta_norm':latest['update']['parameter_delta_norm']}))
