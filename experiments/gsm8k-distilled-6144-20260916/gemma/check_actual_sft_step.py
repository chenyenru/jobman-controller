"""CPU regression of pinned MaxText SFT backward/JIT with external accumulation.

Uses the exact source method and installed runtime; a tiny linear fixture, not
full-model training, evaluation, or the required TPU smoke.
"""
import ast,hashlib,json,time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from flax.nnx import tracers

ROOT=Path(__file__).parent
SOURCE=ROOT.parent/'sft-runtime-sources/maxtext/src/maxtext/trainers/post_train/sft/train_sft.py'
raw=SOURCE.read_text()
reference=ROOT/'runtime-source-review/train_sft.py'
assert hashlib.sha256(SOURCE.read_bytes()).digest()==hashlib.sha256(reference.read_bytes()).digest()
cls=next(n for n in ast.parse(raw).body if isinstance(n,ast.ClassDef) and n.name=='MaxTextPeftTrainer')
method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='create_train_step_fn')
namespace=dict(Any=Any,nnx=nnx,jax=jax,jnp=jnp,optax=optax,tracers=tracers)
exec(compile(ast.Module(body=[method],type_ignores=[]),str(SOURCE),'exec'),namespace)
class Config:
 max_seq_token_per_tpu=None
 def get_with_default(self,key,default):return 1 if key=='gradient_accumulation_steps' else default

model=nnx.Linear(2,1,param_dtype=jnp.bfloat16,dtype=jnp.bfloat16,rngs=nnx.Rngs(42))
loss=lambda m,x,y:jnp.mean((m(x).astype(jnp.float32)-y)**2)
context=SimpleNamespace(model=model,loss_fn=loss,_has_aux=False,gen_model_input_fn=lambda x:x,_lora_enabled=False,config=Config())
step=namespace['create_train_step_fn'](context)
# Exact adapter uses four-microbatch Optax accumulation with native direct path.
base=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(1e-5,b1=.9,b2=.95,eps=1e-8,weight_decay=.1,mu_dtype=jnp.bfloat16))
optimizer=nnx.Optimizer(model,optax.MultiSteps(base,4,use_grad_mean=True),wrt=nnx.Param)
initial=jax.tree.map(lambda x:np.asarray(x).copy(),nnx.state(model))
batches=[dict(x=jnp.asarray([[i+1.,2.]],dtype=jnp.bfloat16),y=jnp.asarray([[3.]],dtype=jnp.float32)) for i in range(4)]
grads=[nnx.grad(loss)(model,**b) for b in batches]
mean=jax.tree.map(lambda *xs:sum(x.astype(jnp.float32) for x in xs)/4.,*grads)
reference_tx=base.init(nnx.state(model));updates,_=base.update(mean,reference_tx,nnx.state(model));expected=optax.apply_updates(nnx.state(model),updates)
compiled=nnx.jit(step)
losses=[]
for i,batch in enumerate(batches):
 value,aux,norm=compiled(model,optimizer,None,batch,i==3)
 losses.append(float(value));assert np.isfinite(value) and np.isfinite(norm)
 if i<3:
  for a,b in zip(jax.tree.leaves(nnx.state(model)),jax.tree.leaves(initial)):np.testing.assert_array_equal(a,b)
# BF16 model updates may round to zero at 1e-5; verify actual Adam update count too.
counts=[int(np.asarray(x)) for x in jax.tree.leaves(nnx.state(optimizer,nnx.optimizer.OptState)) if getattr(x,'shape',None)==() and jnp.issubdtype(x.dtype,jnp.integer)]
assert 1 in counts,counts
for a,b in zip(jax.tree.leaves(nnx.state(model)),jax.tree.leaves(expected)):np.testing.assert_allclose(np.asarray(a,dtype=np.float32),np.asarray(b,dtype=np.float32),rtol=.02,atol=.0001)
result=dict(checked_at=time.time(),state='PINNED_SFT_JITTED_BACKWARD_CPU_PASSED',source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),method_sha256=hashlib.sha256(ast.get_source_segment(raw,method).encode()).hexdigest(),jax=jax.__version__,microbatches=4,adam_updates=1,losses=losses,integer_optimizer_counters=counts,model_dtype='bfloat16',optimizer_mu_dtype='bfloat16',tpu_smoke_passed=False,scope='Exact pinned MaxText create_train_step_fn; tiny CPU fixture, excludes full trainer loop, full-model memory and TPU execution')
(ROOT/'actual-sft-step-validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
