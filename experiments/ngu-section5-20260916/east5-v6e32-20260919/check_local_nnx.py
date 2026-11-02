import tempfile
import numpy as np,jax,jax.numpy as jnp,optax,orbax.checkpoint as ocp,ml_dtypes
from flax import nnx
from jax.experimental import multihost_utils
params=nnx.State({'layer':{'kernel':nnx.Param(jnp.arange(12,dtype=jnp.float32).reshape(3,4))}})
tx=optax.adamw(1e-6);opt=tx.init(params)
full={'params':params,'optimizer':opt}
cpu=jax.tree.map(lambda a:np.array(multihost_utils.process_allgather(a,tiled=True),copy=True),full)
pure=jax.tree.map(lambda v:{'value':np.asarray(v[...],dtype=ml_dtypes.bfloat16)},cpu['params'],is_leaf=lambda x:isinstance(x,nnx.Variable))
options=ocp.options.MultiprocessingOptions(primary_host=None,active_processes={0},barrier_sync_key_prefix='local-0')
with tempfile.TemporaryDirectory() as root:
 with ocp.StandardCheckpointer(multiprocessing_options=options,use_ocdbt=False) as c:
  c.save(root+'/training',cpu);c.wait_until_finished();c.save(root+'/weights',pure);c.wait_until_finished()
 with ocp.StandardCheckpointer() as c:
  restored=c.restore(root+'/training',target=full)
 for x,y in zip(jax.tree.leaves(full),jax.tree.leaves(restored),strict=True):np.testing.assert_array_equal(x,y)
print('NNX full optimizer checkpoint roundtrip passed')
