from ops import *
from jobman.external import ExternalRuns
import hashlib
path=ROOT/'monitor-state.json';state=json.loads(path.read_text());assert state['failures']==3
state.update(reason='RESOURCE_EXHAUSTED during optax.apply_updates after all 16 gradient microbatches; 23.75MB allocation requested with 19.34MB free',diagnostic='Batch sharding fixed. Optimizer application materialized separate updates and new parameters while retaining gradients and old state.',prepared_fix='Fuse Adam and apply_updates; donate consumed gradient, optimizer, and parameter buffers. Prepared locally, not staged or launched.',phase='PAUSED_RETRIES_PENDING');path.write_text(json.dumps(state,indent=2))
store=ExternalRuns(Database());claim=json.loads((ROOT/'claim.json').read_text());row=next(r for r in store.rows(EID) if r['run_id']==claim['run_id']);detail=json.loads(row.get('detail') or '{}');detail.update(phase=state['phase'],recovery_failures_without_progress=3,recovery_blocker=state['reason'],last_durable_optimizer_step=25,prepared_fix=state['prepared_fix'],prepared_fix_path=str(ROOT/'update.py'),prepared_fix_sha256=hashlib.sha256((ROOT/'update.py').read_bytes()).hexdigest(),rollout_preserved=True)
store.observe(claim['claim_token'],'UNKNOWN',detail=json.dumps(detail));print('Jobman records pending, three failures, step25 retained, memory fix awaiting authorized retry')
