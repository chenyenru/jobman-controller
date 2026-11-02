from ops import *
from jobman.external import ExternalRuns
import hashlib
store=ExternalRuns(Database());claim=json.loads((ROOT/'claim.json').read_text());row=next(r for r in store.rows(EID) if r['run_id']==claim['run_id']);detail=json.loads(row.get('detail') or '{}')
detail.update(requested_continuation_tpu=NAME,restored_from_optimizer_step=25,active_launch_attempt=2,topology_fix='Construct eight global input rows using actual mesh shard indices; preserve 8 prompts x16 completions, BF16 model/FP32 optimizer and step25 full state',reused_rollout=str(ROOT/'step-00025/accepted-batch.json'),adapter_sha256={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['update.py','broker.py']},recovery_failures_without_progress=2,hf_upload_status='TOKEN_TRANSFER_APPROVAL_PENDING')
store.observe(claim['claim_token'],'RUNNING',detail=json.dumps(detail));print('Recorded topology fix and pending upload approval')
