from ops import *
from jobman.external import ExternalRuns
c=json.loads((ROOT/'claim.json').read_text());db=Database();ex=ExternalRuns(db);run=next(r for r in ex.rows(EID) if r['run_id']==c['run_id'])
detail=json.loads(run.get('detail') or '{}');identity=db.resource_observation_identity(RID)
detail.update(phase='MULTIHOST_STARTUP',worker_ids=list(range(8)),local_devices=4,global_devices=32,restore_step=19,protocol_hash=json.loads((ROOT/'protocol.json').read_text())['protocol_hash'],tracking=dict(schema_version=1,root=str(ROOT),workers=8,total_steps=1000,resource_id=RID,identity=identity,log='worker.log',status='worker-status.json',adapter='sync-grpo-multihost'),checkpoint_policy=dict(recovery='shared regional bucket fallback',save_every_optimizer_steps=1,hf_upload_every_optimizer_steps=5,hf_repo='dureduck/'+EID))
ex.observe(c['claim_token'],'UNKNOWN',detail=json.dumps(detail));print('Registered eight-worker multihost runtime and checkpoint policy')
