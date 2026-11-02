import jax,jax.numpy as j
import numpy as np
from objective import loss,centered
r=j.array([[1.,0.,0.,1.],[0.,0.,0.,0.]])
np.testing.assert_allclose(centered(r),[[.5,-.5,-.5,.5],[0,0,0,0]])
new=j.array([[-.2,-2.,-.5],[-1.,-.1,-3.]])
old=j.array([[-1.,-1.,-1.],[-1.,-1.,-1.]])
behavior=old-2
adv=j.array([[.5],[-.5]])
mask=j.array([[1,1,0],[1,1,1]],dtype=bool)
den=mask.sum()
ratio=np.exp(np.array(new-old));a=np.array(adv)
expected=np.where(np.array(mask),np.maximum(-a*ratio,-a*np.clip(ratio,.8,1.272))*2,0).sum()/5
np.testing.assert_allclose(loss(new,old,behavior,adv,mask,den),expected,rtol=1e-6)
full=jax.grad(loss)(new,old,behavior,adv,mask,den)
parts=j.concatenate([jax.grad(loss)(new[i:i+1],old[i:i+1],behavior[i:i+1],adv[i:i+1],mask[i:i+1],den) for i in range(2)])
np.testing.assert_allclose(full,parts,rtol=1e-6)
assert float(full[0,2])==0
assert np.isfinite(np.array(full)).all()
print('PASS: centered advantages, asymmetric clipping, TIS cap, masks and full-batch microbatch denominator')
