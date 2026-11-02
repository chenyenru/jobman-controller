from ops import *
from jobman.external import ExternalRuns
c=json.loads((ROOT/'claim.json').read_text());db=Database();ex=ExternalRuns(db);run=next(r for r in ex.rows(EID) if r['run_id']==c['run_id']);i=db.resource_observation_identity(RID)
try:ExactTpuReader().describe(i)
except ValueError as e:
 if 'HTTP 404: exact resource not found' not in str(e):raise
else:raise RuntimeError('Refusing to mark a TPU that still exists absent')
detail=json.loads(run.get('detail') or '{}');detail.update(phase='PENDING_MULTIHOST_CAPACITY',runtime_failure='Selected eight-worker v5p-64 was deleted by Cloud TPU; exact node returns HTTP 404.',last_measured_optimizer_step=19,new_optimizer_progress_confirmed=False,checkpoint='gs://rebecca_east5/ngu-sync-grpo/multihost-20260919/'+c['run_id']+'/import-step19',wandb_urls=['https://wandb.ai/yec01764/ngu-base-replication/runs/qwen3-deepscaler-v5p64-'+c['run_id'][:8]],interruption_at='2026-09-19T00:50:49.234328197Z',diagnosis='Rollout engine initialization failed before the VM became unreachable; root-cause log was not recovered. W&B dependency failure was fixed. Multihost optimizer execution remains unverified.')
(ROOT/'interruption.json').write_text(json.dumps(dict(detail,recorded_at=time.time()),indent=2))
if run['state'] not in ('LOST','SUCCEEDED'):run=ex.observe(c['claim_token'],'ABSENT',detail=json.dumps(detail))
print(run['state'])
