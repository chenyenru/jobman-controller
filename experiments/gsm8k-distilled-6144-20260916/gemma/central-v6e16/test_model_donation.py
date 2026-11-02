import jax,jax.numpy as jnp,numpy as np,optax
from flax import nnx
class Model(nnx.Module):
 def __init__(self):self.w=nnx.Param(jnp.arange(128,dtype=jnp.float32)/128)
def step(model,optimizer,grad_accumulator,inputs):
 loss,grads=nnx.value_and_grad(lambda m:jnp.mean((m.w[...] - inputs)**2))(model)
 optimizer.update(model,grads)
 return loss
m=Model();n=Model();a=nnx.Optimizer(m,optax.adamw(1e-5),wrt=nnx.Param);b=nnx.Optimizer(n,optax.adamw(1e-5),wrt=nnx.Param)
f=nnx.jit(step,donate_argnames=('optimizer','grad_accumulator'));g=nnx.jit(step,donate_argnames=('model','optimizer','grad_accumulator'))
for i in range(3):
 x=jnp.sin(jnp.arange(128)+i);u=f(m,a,None,x);v=g(n,b,None,x)
 np.testing.assert_allclose(u,v);np.testing.assert_array_equal(m.w[...],n.w[...])
# Model remains usable after repeated donated calls and can be serialized as state.
assert np.isfinite(np.asarray(nnx.state(n).w.value)).all()
print('PASS: donated and undonated NNX updates match for 3 steps; updated model state remains usable')
