import sys,tempfile,pickle,subprocess,os
from pathlib import Path
import jax,jax.numpy as jnp,numpy as np,optax,orbax.checkpoint as ocp
from flax import nnx
params=nnx.State({'layer':{'kernel':nnx.Param(jnp.arange(12,dtype=jnp.float32).reshape(3,4))}})
full={'params':params,'optimizer':optax.adamw(1e-6).init(params)}
cpu=jax.tree.map(np.asarray,full)
with tempfile.TemporaryDirectory() as d:
 root=Path(d);source=root/'input.pkl'
 with source.open('wb') as f:pickle.dump(cpu,f,protocol=5)
 env=os.environ.copy();env['JAX_PLATFORMS']='cpu';env['GRPO_WORKER']='7'
 subprocess.run([sys.executable,str(Path(__file__).with_name('local_checkpoint_writer.py')),str(source),str(root/'checkpoint')],check=True,env=env)
 with ocp.StandardCheckpointer() as c:restored=c.restore(root/'checkpoint/training',target=full)
 for x,y in zip(jax.tree.leaves(full),jax.tree.leaves(restored),strict=True):np.testing.assert_array_equal(x,y)
print('Isolated writer pickle/full-state roundtrip passed with worker=7')
