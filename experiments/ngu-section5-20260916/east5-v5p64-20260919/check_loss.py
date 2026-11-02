import jax,jax.numpy as jnp,numpy as np
from objective import loss
rng=np.random.default_rng(42)
old=jnp.asarray(rng.normal(size=(8,16,9)),dtype=jnp.float32);behavior=old+.03
mask=jnp.asarray(rng.random((8,16,9))>.3);adv=jnp.asarray(rng.normal(size=(8,16,1)),dtype=jnp.float32);den=mask.sum()
def serial(theta):return sum(loss(old[g,c]+theta,old[g,c],behavior[g,c],adv[g,c],mask[g,c],den) for g in range(8) for c in range(16))
def batched(theta):return sum(loss(old[:,c]+theta,old[:,c],behavior[:,c],adv[:,c],mask[:,c],den) for c in range(16))
for theta in [.01,.5,-.5]:
 np.testing.assert_allclose(serial(theta),batched(theta),rtol=2e-6,atol=2e-6)
 np.testing.assert_allclose(jax.grad(serial)(theta),jax.grad(batched)(theta),rtol=2e-6,atol=2e-6)
print('128-response objective and gradient preserved across 8-way microbatches')
