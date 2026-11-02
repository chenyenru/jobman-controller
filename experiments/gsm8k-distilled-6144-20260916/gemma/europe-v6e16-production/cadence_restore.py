"""Resume this production run from a committed native full-state checkpoint."""
import json,os
from pathlib import Path
URI='gs://rebecca_europe_west4/afterpretraining/sft-gsm8k/gemma4-cot6144-europe-v6e16/production-20260918-r1/gemma4-cot6144-europe-v6e16-production-20260918-r1/checkpoints'
def verify_receipt(path,step):
 r=json.loads(Path(path).read_text())
 if type(step) is not int or not 0<step<233 or r.get('checkpoint_step')!=step or r.get('checkpoint_dir','').rstrip('/')!=URI:raise ValueError('Unexpected native restore binding')
 if not {'model_params','optimizer_state'}<=set(r.get('checkpointables',[])):raise ValueError('Incomplete native checkpoint')
 return r

def install(manager_class,expected_step):
 original=manager_class.maybe_restore
 def restore(self,model,optimizer=None,step=None,**kwargs):
  r=verify_receipt(os.environ['COT_RESTORE_RECEIPT'],expected_step)
  if optimizer is None or kwargs.get('restore_only_lora_params') or self.latest_step()!=expected_step:raise ValueError('Refusing partial or stale restore')
  m=self._checkpointer.checkpointables_metadata(expected_step)
  if not {'model_params','optimizer_state'}<=set(m.metadata) or dict(m.custom_metadata)!=r['native_metadata']:raise ValueError('Native metadata mismatch')
  result=original(self,model,optimizer=optimizer,step=expected_step,**kwargs)
  if result[0]!=expected_step or dict(result[1])!=r['native_metadata']:raise ValueError('Restored state mismatch')
  from flax import nnx
  import jax,numpy as np
  scalars={}
  for path,value in jax.tree_util.tree_leaves_with_path(nnx.state(optimizer,nnx.optimizer.OptState)):
   if getattr(value,'shape',None)==():scalars[jax.tree_util.keystr(path)]=np.asarray(value).item()
  if [v for k,v in scalars.items() if 'mini_step' in k]!=[0] or [v for k,v in scalars.items() if 'gradient_step' in k]!=[expected_step]:raise ValueError('Optimizer boundary mismatch')
  (Path(__file__).parent/'restored-state.json').write_text(json.dumps(dict(step=expected_step,source=URI,optimizer_scalars=scalars,target_resume_microbatches=expected_step*2),indent=2)+'\n')
  print(f'FULL_STATE_RESTORED step={expected_step} consumed_examples={expected_step*32}',flush=True)
  return result
 manager_class.maybe_restore=restore
 return original
