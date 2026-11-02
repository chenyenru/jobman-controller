from pathlib import Path
import ast
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh,NamedSharding,PartitionSpec as P
import gemma_safe_transfer as g
R=Path(__file__).resolve().parent.parent
source=(R/'test_gemma_safe_transfer.py').read_text()
f=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='test_ep_consumer_preserves_expert_function_with_tp_stored_weights')
f.decorator_list=[]
s=ast.unparse(f).replace('len(devices) >= 4','len(devices) == 8').replace("devices[:4].reshape(mesh_shape), ('attn_dp_expert', 'model')","devices.reshape(mesh_shape), ('attn_dp_expert', 'expert', 'model')").replace('(4,','(8,').replace("P('attn_dp_expert', None, 'model')","P(('attn_dp_expert','expert'), None, 'model')").replace("P('attn_dp_expert', 'model', None)","P(('attn_dp_expert','expert'), 'model', None)").replace('mesh_shape[1]','mesh_shape[2]')
exec(compile(s,'actual eight-device transfer regression','exec'))
test_ep_consumer_preserves_expert_function_with_tp_stored_weights((1,4,2))
print('PASS: eight-device EP consumer preserves expert function; old packing fails negative control')
