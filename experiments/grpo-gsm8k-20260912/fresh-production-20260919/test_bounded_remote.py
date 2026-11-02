import sys,shlex
sys.path.insert(0,'/home/rebecca/grpo-gsm8k-20260912/fresh-production-20260919');import launch as p
code='''import sys
sys.path.insert(0,'/home/rebecca/grpo-gsm8k-20260912')
sys.path.insert(0,'/home/rebecca/grpo-gsm8k-20260912/maxtext-cc79eb8b0172849875f9dd767946113dc9c40d28/src')
import jax,numpy as np
from flax import nnx
from jax.sharding import Mesh,NamedSharding,PartitionSpec
from gemma_bounded_init import create_bounded
class Tiny(nnx.Module):
 def __init__(self):
  r=nnx.Rngs(42);self.a=nnx.Param(jax.random.normal(r.params(),(8,8)));self.b=nnx.Param(jax.random.normal(r.params(),(8,4)));self.r=r
mesh=Mesh(np.array(jax.devices()),('x',));sh=NamedSharding(mesh,PartitionSpec())
a=nnx.eval_shape(Tiny);g,s=nnx.split(a);shard=jax.tree.map(lambda _:sh,s)
with jax.set_mesh(mesh):
 baseline=jax.jit(lambda:nnx.state(Tiny()),out_shardings=shard)()
 actual=nnx.state(create_bounded(a,Tiny,mesh,shard,max_group_bytes=64))
for x,y in zip(jax.tree.leaves(baseline),jax.tree.leaves(actual),strict=True):
 if jax.dtypes.issubdtype(x.dtype,jax.dtypes.prng_key):x,y=jax.random.key_data(x),jax.random.key_data(y)
 np.testing.assert_array_equal(np.asarray(x),np.asarray(y))
print('BOUNDED_INIT_EXACT_VALUES_AND_RNG_PASSED')
'''
print(p.x.ssh('JAX_PLATFORMS=cpu /home/rebecca/grpo-gsm8k-runtime/venv/bin/python -c '+shlex.quote(code),timeout=90))
