"""Tiny CPU multihost test; never touches TPU or workload claims."""
import json,sys
from pathlib import Path
import jax
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from memory_kind_transfer import move_memory_kind,wrap_reshard
from jax.sharding import Mesh,NamedSharding,PartitionSpec as P
rank=int(sys.argv[1]);jax.distributed.initialize(coordinator_address=sys.argv[2],num_processes=2,process_id=rank)
devices=np.asarray(jax.devices());source=NamedSharding(Mesh(devices,('x',)),P('x'))
target=NamedSharding(Mesh(devices[::-1],('x',)),P('x'))
expected=np.arange(32,dtype=np.float32)
x=jax.make_array_from_callback(expected.shape,source,lambda i:expected[i])
host=move_memory_kind(x,source.with_memory_kind('pinned_host'))
assert not host.is_fully_addressable
out=wrap_reshard(lambda source,target:jax.device_put(source,target))(host,target)
for shard in out.addressable_shards:np.testing.assert_array_equal(np.asarray(shard.data),expected[shard.index])
for shard in host.addressable_shards:np.testing.assert_array_equal(np.asarray(shard.data),expected[shard.index])
assert out.sharding==target
print(json.dumps({'rank':rank,'process_count':jax.process_count(),'global_devices':jax.device_count(),'local_devices':jax.local_device_count(),'source_memory_kind':host.sharding.memory_kind,'destination_memory_kind':out.sharding.memory_kind,'values_match':True}),flush=True)
jax.distributed.shutdown()
