"""Bounded CPU test of native Tunix full-state save/restore and next update."""
import importlib.util,json,tempfile,sys,types
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
import orbax.checkpoint as ocp
import regional_checkpoint as transport
from test_regional_checkpoint import Bucket

source=Path(__file__).parent/'runtime-source-review/tunix-pinned/checkpoint_manager.py'
# Isolate the exact options module; this process imports no installed trainer.
package=types.ModuleType('tunix');package.__path__=[]
sub=types.ModuleType('tunix.sft');sub.__path__=[]
sys.modules['tunix']=package;sys.modules['tunix.sft']=sub
option_spec=importlib.util.spec_from_file_location('tunix.sft.checkpoint_options',source.with_name('checkpoint_options.py'))
options=importlib.util.module_from_spec(option_spec)
sys.modules[option_spec.name]=options;option_spec.loader.exec_module(options)
sub.checkpoint_options=options
spec=importlib.util.spec_from_file_location('cot_checkpoint',source)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def make():
 model=nnx.Linear(2,1,rngs=nnx.Rngs(42))
 tx=optax.MultiSteps(optax.chain(optax.clip_by_global_norm(1.0),optax.adamw(1e-5,b1=.9,b2=.95,eps=1e-8,weight_decay=.1)),every_k_schedule=4,use_grad_mean=True)
 return model,nnx.Optimizer(model,tx,wrt=nnx.Param)

def update(model,optimizer,start):
 for i in range(start,start+4):
  x=jnp.asarray([[float(i+1),2.0]],dtype=jnp.float32)
  grads=nnx.grad(lambda a:jnp.mean((a(x)-3.)**2))(model)
  optimizer.update(model,grads)

def same(a,b):
 la=jax.tree.leaves(nnx.state(a));lb=jax.tree.leaves(nnx.state(b))
 assert len(la)==len(lb)
 for x,y in zip(la,lb):np.testing.assert_array_equal(np.asarray(x),np.asarray(y))

with tempfile.TemporaryDirectory(prefix='gemma-cot-resume-') as tmp:
 first,opt=make();update(first,opt,0)
 meta=dict(checkpoint_kind='full-model-and-optimizer',recipe_hash='fixture',data_hash='fixture',optimizer_steps=1,consumed_microbatches=4)
 manager=m.CheckpointManager(tmp,ocp.CheckpointManagerOptions(save_interval_steps=1,enable_async_checkpointing=False))
 assert manager.save(1,first,opt,force=True,custom_metadata=meta)
 manager.close()
 bucket=Bucket()
 receipt=transport.publish_to(Path(tmp)/'1',1,'fixture','fixture',bucket)
 restored_root=Path(tmp)/'download';restored_root.mkdir()
 transport.restore_from(receipt,restored_root/'1','fixture','fixture',bucket)
 second,opt2=make();manager=m.CheckpointManager(str(restored_root),ocp.CheckpointManagerOptions(enable_async_checkpointing=False))
 items=manager._checkpointer.checkpointables_metadata(1).metadata
 assert 'optimizer_state' in items and 'model_params' in items
 from native_restore import install
 install(m.CheckpointManager, 1)
 step,restored=manager.maybe_restore(second,opt2,step=1)
 assert step==1 and restored==meta
 same(first,second);same(opt,opt2)
 update(first,opt,4);update(second,opt2,4)
 same(first,second);same(opt,opt2);manager.close()
result=dict(status='CPU_NATIVE_TRANSPORT_NEXT_UPDATE_PASSED',jax=jax.__version__,checkpoint_source=str(source),limits='Native Tunix tiny CPU fixture with in-memory object transport; identical model/Adam state and next update after downloaded checkpoint restore. Not full-model TPU or live GCS validation.')
Path(__file__).with_name('pinned-checkpoint-transport-validation.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
