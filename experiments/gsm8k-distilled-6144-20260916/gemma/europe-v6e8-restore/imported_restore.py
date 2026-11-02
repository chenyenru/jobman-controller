"""Strict source-only full-state restore; target writes use a separate run prefix."""
import json,os
from pathlib import Path
SOURCE_RECIPE='5cb0afb78619ace9f4bc6a17f0f0e59c5e0bd6bc9948d12a7615f42776c918a2'
REV='e68b5fe3b1492884f8299b515eff81ed42c42395'
SOURCE='gs://rebecca_europe_west4/afterpretraining/gsm8k-synthetic-cot6144/hf-import-step1-20260918/'+REV+'/native_checkpoint'
def verify_import(receipt_path):
 from google.cloud import storage
 r=json.loads(Path(receipt_path).read_text())
 if r.get('checkpoint_dir')!=SOURCE or r.get('hf_revision')!=REV or r.get('file_count')!=312 or r.get('total_bytes')!=120439852908 or r.get('all_sha256_and_crc32c_verified') is not True:raise ValueError('Unverified HF import')
 b=storage.Client().bucket('rebecca_europe_west4');b.reload(timeout=30)
 if b.location.upper()!='EUROPE-WEST4':raise ValueError('Checkpoint locality mismatch')
 prefix=SOURCE.split('/',3)[3].rsplit('/',1)[0]
 if json.loads(b.blob(prefix+'/IMPORT_COMMITTED.json').download_as_bytes(timeout=60))!=r:raise ValueError('Import commit mismatch')
 return r

def install(manager_class,expected_step):
 if expected_step!=1:raise ValueError('Only step-one restore authorized')
 original=manager_class.maybe_restore
 def restore(self,model,optimizer=None,step=None,**kwargs):
  if optimizer is None or kwargs.get('restore_only_lora_params') or self.latest_step() is not None:raise ValueError('Refusing partial restore or existing output run')
  r=verify_import(os.environ['COT_RESTORE_RECEIPT'])
  source=manager_class(SOURCE,options=self._options)
  try:
   if source.latest_step()!=1:raise ValueError('Source checkpoint changed')
   m=source._checkpointer.checkpointables_metadata(1)
   if not {'model_params','optimizer_state'}<=set(m.metadata) or dict(m.custom_metadata)!=r['native_metadata']:raise ValueError('Incomplete native checkpoint')
   result=original(source,model,optimizer=optimizer,step=1,**kwargs)
   if result[0]!=1 or result[1]['recipe_hash']!=SOURCE_RECIPE:raise ValueError('Unexpected restored state')
   # Verify a completed accumulation boundary and retained optimizer schedule counters.
   from flax import nnx
   import jax,numpy as np
   scalars={}
   for path,value in jax.tree_util.tree_leaves_with_path(nnx.state(optimizer,nnx.optimizer.OptState)):
    a=np.asarray(value) if getattr(value,'shape',None)==() else None
    if a is not None:scalars[jax.tree_util.keystr(path)]=a.item()
   minis=[v for k,v in scalars.items() if 'mini_step' in k];grads=[v for k,v in scalars.items() if 'gradient_step' in k]
   if minis!=[0] or grads!=[1]:raise ValueError('Optimizer is not at the verified step-one boundary')
   (Path(__file__).parent/'restored-state.json').write_text(json.dumps(dict(step=1,source=SOURCE,optimizer_scalars=scalars,source_consumed_examples=32,target_resume_microbatches=4),indent=2)+'\n')
   print('FULL_STATE_RESTORED step=1 consumed_examples=32',flush=True)
   return result
  finally:source.close()
 manager_class.maybe_restore=restore
 return original
