import tempfile
from flax import nnx
from qwen3vl.grpo.tracking import checkpoint_restore_args
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
root=Path(tempfile.mkdtemp())/'checkpoint'
saved={'optimizer':nnx.State({'slots':{0:nnx.OptState(jnp.asarray([1.000123,0.0001234567],dtype=jnp.float32))}}),'model':jnp.ones(2,dtype=jnp.bfloat16)}
checkpointer=ocp.PyTreeCheckpointer();checkpointer.save(root,saved)
target=jax.tree.map(lambda x:x.astype(jnp.bfloat16),saved)
metadata=checkpointer.metadata(root).item_metadata.tree
args=checkpoint_restore_args(target,metadata)
actual=checkpointer.restore(root,args=ocp.args.PyTreeRestore(item=target,restore_args=args))
assert actual['optimizer']['slots'][0].value.dtype==jnp.float32,actual['optimizer']['slots'][0].value.dtype
np.testing.assert_array_equal(np.asarray(actual['optimizer']['slots'][0].value),np.asarray(saved['optimizer']['slots'][0].value))
print('PASS: float32 optimizer moments restored exactly despite bf16 initialization')
assert actual['model'].dtype==jnp.bfloat16
