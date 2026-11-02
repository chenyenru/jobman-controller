"""CPU numerical check of SFT external accumulation with the pinned native class."""
import ast
import hashlib
import json
from pathlib import Path
from typing import Any
import time
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from multisteps_accumulator import EXPECTED_CLASS_SHA256, guarded_class

root=Path(__file__).parent
source=(root/'runtime-source-review/tunix-pinned/peft_trainer.py').read_text()
node=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='GradientAccumulator')
assert hashlib.sha256(ast.get_source_segment(source,node).encode()).hexdigest()==EXPECTED_CLASS_SHA256
scope=dict(nnx=nnx,jax=jax,jnp=jnp,Any=Any,DTypeLike=Any)
exec(compile(ast.Module(body=[node],type_ignores=[]),'pinned-native-accumulator','exec'),scope)
model=nnx.Linear(2,1,rngs=nnx.Rngs(42))
original=scope['GradientAccumulator'](model,nnx.Param)
native_bytes=sum(x.size*x.dtype.itemsize for x in jax.tree.leaves(original.grads))
assert native_bytes>0
acc=guarded_class(scope['GradientAccumulator'])(model,nnx.Param)
assert not jax.tree.leaves(acc.grads)
for method in (acc.add,acc.get,acc.reset):
 try:method();raise AssertionError('Native accumulation unexpectedly allowed')
 except RuntimeError:pass
initial=jax.tree.map(lambda x:np.asarray(x).copy(),nnx.state(model))
base=optax.chain(optax.clip_by_global_norm(1.),optax.sgd(.1))
optimizer=nnx.Optimizer(model,optax.MultiSteps(base,4,use_grad_mean=True),wrt=nnx.Param)
grads=nnx.grad(lambda m:jnp.mean(m(jnp.ones((1,2)))**2))(model)
reference=base.init(nnx.state(model));updates,_=base.update(grads,reference,nnx.state(model))
expected=optax.apply_updates(nnx.state(model),updates)
for i in range(4):
 optimizer.update(model,grads)
 if i<3:
  for a,b in zip(jax.tree.leaves(nnx.state(model)),jax.tree.leaves(initial)):np.testing.assert_array_equal(a,b)
for a,b in zip(jax.tree.leaves(nnx.state(model)),jax.tree.leaves(expected)):np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-7)
result=dict(checked_at=time.time(),state='CPU_EXTERNAL_ACCUMULATION_PASSED',native_fixture_buffer_bytes=native_bytes,unused_buffer_bytes_after=0,microbatches=4,optimizer_updates=1,model_unchanged_first_three=True,mean_gradient_reference_matches=True,native_operations_rejected=True,tpu_smoke_passed=False)
(root/'multisteps-accumulator-validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
