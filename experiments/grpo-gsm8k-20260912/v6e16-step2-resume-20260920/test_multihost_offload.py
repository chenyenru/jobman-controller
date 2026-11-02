"""Small two-process CPU regression for the exact distributed offload implementation."""
import sys,json
from types import SimpleNamespace as NS
import jax,numpy as np
from flax import nnx
from gemma_serial_residency import Residency
rank=int(sys.argv[1]);jax.distributed.initialize(coordinator_address=sys.argv[2],num_processes=2,process_id=rank)
mesh=jax.sharding.Mesh(np.asarray(jax.devices()),('x',));sh=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec('x'))
expected=np.arange(32,dtype=np.float32);a=jax.make_array_from_callback(expected.shape,sh,lambda i:expected[i]);b=jax.make_array_from_callback(expected.shape,sh,lambda i:expected[i]+100)
assert not a.is_fully_addressable
actor=nnx.Dict(w=nnx.Param(a));model=nnx.Dict(w=nnx.Param(a),v=nnx.Param(b));runner=NS(state=nnx.state(model),model=model,drafter=None);runner.state_leaves=tuple(jax.tree.leaves(runner.state));events=[]
sampler=NS(_model_runner=runner,llm=NS(reset_prefix_cache=lambda:events.append('reset'),collective_rpc=events.append));r=Residency(sampler,actor);r.suspend()
assert not a.is_deleted() and b.is_deleted();assert all(x.sharding.memory_kind=='pinned_host' for x in runner.state_leaves)
r.restore();assert events==['reset','delete_kv_cache']
for name,offset in [('w',0),('v',100)]:
 value=runner.state[name][...];assert value.sharding==sh
 for shard in value.addressable_shards:np.testing.assert_array_equal(np.asarray(shard.data),expected[shard.index]+offset)
print(json.dumps(dict(rank=rank,global_devices=jax.device_count(),local_devices=jax.local_device_count(),round_trip=True,actor_alias_preserved=True)),flush=True);jax.distributed.shutdown()
