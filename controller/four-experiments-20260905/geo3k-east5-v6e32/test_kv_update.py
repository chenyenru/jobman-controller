"""Exact output/gradient checks against the production ragged-cache oracle."""
import unittest
import jax
import jax.numpy as jnp
import numpy as np
import kv_update
from kv_update import update_kv_cache
kv_update.FAST_PATH=True


def oracle(c,u,e):
    return jax.vmap(lambda row,value,index:jax.lax.dynamic_update_slice(row,value,(index,0,0)))(c,u,e)

class KVUpdateTest(unittest.TestCase):
    def test_values_and_gradients(self):
        for batch in (1,8,16):
            for width in (1,3):
                shape=(batch,11,2,4)
                for dtype in (jnp.float32,jnp.bfloat16):
                    c=jnp.arange(np.prod(shape),dtype=jnp.float32).reshape(shape).astype(dtype)
                    u=jnp.ones((batch,width,2,4),dtype=dtype)*-3
                    cursors=[jnp.full((batch,),i,dtype=jnp.int32) for i in (0,4,10,-1,-15)]
                    cursors.append(jnp.arange(batch,dtype=jnp.int32)%11)
                    for e in cursors:
                        a=jax.jit(oracle)(c,u,e)
                        b=jax.jit(update_kv_cache)(c,u,e)
                        np.testing.assert_array_equal(np.asarray(a),np.asarray(b))
                        def loss(fn,x,y):return jnp.sum(fn(x,y,e).astype(jnp.float32)**2)
                        ga=jax.grad(lambda x,y:loss(oracle,x,y),argnums=(0,1))(c,u)
                        gb=jax.grad(lambda x,y:loss(update_kv_cache,x,y),argnums=(0,1))(c,u)
                        for x,y in zip(ga,gb):np.testing.assert_array_equal(np.asarray(x),np.asarray(y))

if __name__=='__main__':unittest.main()
