"""Native CPU checkpoint round trip; no cloud publication or training launch."""
import json,tempfile,time,os
from pathlib import Path
from types import SimpleNamespace
import jax,jax.numpy as jnp,numpy as np,optax
from flax import nnx
from tunix.sft.checkpoint_manager import CheckpointManager
from tunix.sft.checkpoint_options import create_checkpointing_options
from production_checkpoints import save_and_publish,install_periodic_hook
root=Path(__file__).parent
model=nnx.Linear(2,1,rngs=nnx.Rngs(42))
tx=optax.MultiSteps(optax.adamw(1e-5),4,use_grad_mean=True)
optimizer=nnx.Optimizer(model,tx,wrt=nnx.Param)
loss=lambda m:jnp.mean(m(jnp.ones((1,2)))**2)
for _ in range(40):optimizer.update(model,nnx.grad(loss)(model))
original_model=jax.tree.map(lambda x:np.asarray(x).copy(),nnx.state(model))
original_optimizer=jax.tree.map(lambda x:np.asarray(x).copy(),nnx.state(optimizer,nnx.optimizer.OptState))
metadata=dict(checkpoint_kind='full-model-and-optimizer',recipe_hash='fixture',data_hash='fixture',optimizer_steps=10,consumed_microbatches=40)
with tempfile.TemporaryDirectory() as directory:
 manager=CheckpointManager(directory,create_checkpointing_options(enable_async_checkpointing=False))
 def local_publisher(path,step,*args,**kwargs):
  p=Path(path)/str(step)
  for relative in ['_CHECKPOINT_METADATA','model_params/_METADATA','optimizer_state/_METADATA']:assert (p/relative).is_file(),relative
  return {'optimizer_step':step,'local_only':True}
 trainer=SimpleNamespace(train_steps=10,checkpoint_manager=manager,model=model,optimizer=optimizer,custom_checkpoint_metadata=lambda:metadata)
 if os.environ.get('COT_CHECK_PERIODIC_HOOK')=='1':
  class FixtureHooks:
   def on_train_step_end(self,ctx,train_step,train_loss,step_time=0.0):return 'metrics-preserved'
  callback=install_periodic_hook(FixtureHooks,directory,'fixture','fixture',root=directory,run_id='local-fixture',process_count=1,process_index=0,publisher=local_publisher)
  assert callback(FixtureHooks(),trainer,9,float(loss(model)))=='metrics-preserved'
  result={'optimizer_step':10,'local_only':True,'callback_invoked':True}
 else:
  result=save_and_publish(trainer,directory,'fixture','fixture',root=directory,run_id='local-fixture',publisher=local_publisher)
 manager.close()
 restored_model=nnx.Linear(2,1,rngs=nnx.Rngs(99));restored_optimizer=nnx.Optimizer(restored_model,tx,wrt=nnx.Param)
 reader=CheckpointManager(directory,create_checkpointing_options(enable_async_checkpointing=False))
 step,actual_metadata=reader.maybe_restore(restored_model,restored_optimizer,step=10)
 assert step==10 and actual_metadata==metadata
 for actual,expected in zip(jax.tree.leaves(nnx.state(restored_model)),jax.tree.leaves(original_model)):np.testing.assert_array_equal(actual,expected)
 for actual,expected in zip(jax.tree.leaves(nnx.state(restored_optimizer,nnx.optimizer.OptState)),jax.tree.leaves(original_optimizer)):np.testing.assert_array_equal(actual,expected)
 reader.close()
result.update(at=time.time(),state='NATIVE_PERIODIC_CHECKPOINT_CPU_ROUNDTRIP_PASSED',microbatches=40,optimizer_updates=10,model_and_optimizer_equal=True,tpu_smoke_passed=False,cloud_publication_tested=False)
(root/('native-periodic-hook-validation.json' if os.environ.get('COT_CHECK_PERIODIC_HOOK')=='1' else 'native-periodic-checkpoint-validation.json')).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
