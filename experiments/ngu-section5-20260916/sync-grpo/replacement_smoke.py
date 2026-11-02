"""One restored optimizer update, then stop for text/reward and durability review."""
from common import *
from driver import run,idle
from replacement_bootstrap import prepare
import math

def validate_batch(batch,step):
 if batch.get('generation_policy_step')!=step or len(batch.get('groups',[]))!=8:raise ValueError('Wrong restored rollout shape')
 for g in batch['groups']:
  cs=g['completions']
  if len(cs)!=16 or not 0<sum(c['correct'] for c in cs)<16:raise ValueError('Degenerate reward group')
  for c in cs:
   if not c['text'].strip() or not 0<len(c['tokens'])<=8192 or len(c['tokens'])!=len(c['behavior_logps']) or not all(math.isfinite(x) for x in c['behavior_logps']):raise ValueError('Invalid generated text/token probabilities')

def main():
 from checkpoint_io import restore
 p=config();claim=json.loads((R/'claim.json').read_text())
 step=prepare(R,claim,p,restore,run,save,required=True)
 if step!=19:raise ValueError('This recovery smoke requires the approved durable step19')
 work=R/f'step-{step:05d}'
 if (work/'update.json').exists():raise ValueError('Inspect existing update before retry')
 run('generate.py',step)
 batch=json.loads((work/'batch.json').read_text());validate_batch(batch,step)
 save(R/'replacement-text-review.json',dict(run_id=claim['run_id'],step=step,at=time.time(),groups=8,completions=128,structural_validation=True,human_or_agent_text_review_pending=True))
 run('update.py',step)
 run('verify_checkpoint.py',step)
 native=json.loads((R/'checkpoint-restore-verified.json').read_text())
 if native.get('optimizer_step')!=step+1 or native.get('adam_count')!=step+1 or native.get('all_finite') is not True or native.get('master_to_inference_weights_equal') is not True:raise ValueError('Updated native checkpoint verification failed')
 run('durable.py',step+1)
 durable=json.loads((R/'latest-durable.json').read_text())
 if durable['optimizer_step']!=step+1:raise ValueError('Smoke checkpoint not durable')
 save(R/'replacement-smoke.json',dict(run_id=claim['run_id'],boot_id=claim['boot_id'],at=time.time(),optimizer_step=step+1,protocol_hash=p['protocol_hash'],state='UPDATE_AND_DURABILITY_VERIFIED_TEXT_REVIEW_REQUIRED',durable=durable))
 phase('RECOVERY_SMOKE_REVIEW_REQUIRED',optimizer_step=step+1)
if __name__=='__main__':
 try:main()
 except BaseException as e:phase('FAILED',error=str(e));raise
