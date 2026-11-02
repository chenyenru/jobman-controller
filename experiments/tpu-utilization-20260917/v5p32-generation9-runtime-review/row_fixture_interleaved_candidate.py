import os,sys,json
os.environ['JAX_PLATFORMS']='cpu'
os.environ['XLA_FLAGS']='--xla_force_host_platform_device_count=4'
import jax,numpy as np
from jax.sharding import Mesh,NamedSharding,PartitionSpec as P
from jax.experimental import multihost_utils
rank=int(sys.argv[1]);jax.distributed.initialize(coordinator_address='127.0.0.1:'+sys.argv[2],num_processes=4,process_id=rank,initialization_timeout=45)
dev=np.array(jax.devices()).reshape(4,2,2).transpose(1,0,2).reshape(8,2);mesh=Mesh(dev,('fsdp','tensor'));sh=NamedSharding(mesh,P('fsdp',None));x=np.arange(16,dtype=np.int32)[:,None]
y=jax.make_array_from_process_local_data(sh,x)
z=multihost_utils.process_allgather(y[:16],tiled=True)
from global_parity_inputs import shared_global_input
fixed=shared_global_input(x,mesh,("fsdp",None));fz=multihost_utils.process_allgather(fixed,tiled=True)
assert np.array_equal(np.asarray(fz).ravel(),np.arange(16))
print(json.dumps({'rank':rank,'global_shape':list(y.shape),'sliced_rows':np.asarray(z).ravel().tolist(),'explicit_global_rows':np.asarray(fz).ravel().tolist()}),flush=True)
jax.distributed.shutdown()
