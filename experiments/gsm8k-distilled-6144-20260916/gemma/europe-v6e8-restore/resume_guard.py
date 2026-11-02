"""Resume the authorized source checkpoint at a global-example boundary."""
SOURCE_RECIPE='5cb0afb78619ace9f4bc6a17f0f0e59c5e0bd6bc9948d12a7615f42776c918a2'
def validate_resume(step, metadata, *, recipe_hash, data_hash, accumulation=4):
 if step!=1 or accumulation!=4:raise ValueError('Only the authorized step-one topology-change test is supported')
 expected=dict(checkpoint_kind='full-model-and-optimizer',recipe_hash=SOURCE_RECIPE,data_hash=data_hash,optimizer_steps=1,consumed_microbatches=2)
 if any(metadata.get(k)!=v for k,v in expected.items()):raise ValueError('Source full-state checkpoint metadata mismatch')
 # Source: 2 x 16 examples. Destination: 4 x 8 examples. Both consumed 32.
 return 4

def install_data_resume(hook_class, *, recipe_hash, data_hash, accumulation=4):
 original=hook_class.load_next_train_batch
 def load(self,ctx):
  if not getattr(self,'_cot_resume_done',False):
   count=validate_resume(ctx.train_steps,ctx._restored_custom_metadata,recipe_hash=recipe_hash,data_hash=data_hash,accumulation=accumulation)
   if ctx.iter_steps!=count:raise ValueError('Destination trainer microbatch counter mismatch')
   for _ in range(count):
    if original(self,ctx) is None:raise RuntimeError('Dataset exhausted during resume')
   self._cot_resume_done=True
  return original(self,ctx)
 hook_class.load_next_train_batch=load
 return original
