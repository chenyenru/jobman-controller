"""One-minute multi-host Orbax save/restore check against the training checkpoint bucket.

Every host joins JAX distributed, saves a small array sharded over all 32 chips to a
scratch prefix in gs://rebecca_central1 (region-checked first), restores it, compares,
then the primary deletes the scratch prefix. No model weights are touched.
"""
import json,os,sys,time
import jax,jax.numpy as jnp,numpy as np
from jax.sharding import Mesh,NamedSharding,PartitionSpec as PS
worker,coordinator,tag=int(sys.argv[1]),sys.argv[2],sys.argv[3]
jax.distributed.initialize(coordinator_address=coordinator+':8477',num_processes=8,process_id=worker)
import orbax.checkpoint as ocp
from etils import epath
from google.cloud import storage
sys.path.insert(0,'/home/rebecca/geo3k-8b-v5p64-20261009')
from checkpoint_archive import checked_bucket
bucket,region=checked_bucket(storage.Client(),'rebecca_central1')
root=epath.Path(f'gs://rebecca_central1/qwen3vl-8b-geo3k-v5p64-20261009/storage-test-{tag}')
devs=np.array(jax.devices()).reshape(8,4);mesh=Mesh(devs,('fsdp','tp'))
sh=NamedSharding(mesh,PS('fsdp','tp'))
x=jax.make_array_from_callback((256,128),sh,lambda idx:np.arange(256*128,dtype=np.float32).reshape(256,128)[idx])
state={'w':x,'step':np.asarray(7,dtype=np.int64)}
t0=time.time()
mgr=ocp.CheckpointManager(root,options=ocp.CheckpointManagerOptions(max_to_keep=2))
mgr.save(1,args=ocp.args.PyTreeSave(item=state));mgr.wait_until_finished()
saved=time.time()-t0
target={'w':jax.ShapeDtypeStruct((256,128),jnp.float32,sharding=sh),'step':np.asarray(0,dtype=np.int64)}
restored=mgr.restore(1,args=ocp.args.PyTreeRestore(item=target,restore_args=ocp.checkpoint_utils.construct_restore_args(target)))
mgr.close()
ok_local=all(np.array_equal(np.asarray(s.data),np.arange(256*128,dtype=np.float32).reshape(256,128)[s.index]) for s in restored['w'].addressable_shards) and int(restored['step'])==7
from jax.experimental import multihost_utils
oks=multihost_utils.process_allgather(np.asarray(int(ok_local)))
committed=json.loads((root/'1'/'_CHECKPOINT_METADATA').read_text()).get('commit_timestamp_nsecs') is not None
result=dict(rank=jax.process_index(),worker=worker,region=region,uri=str(root),save_seconds=round(saved,2),restored_ok_all_hosts=bool(np.all(oks)),committed=committed,devices=jax.device_count())
multihost_utils.sync_global_devices('storage-test-done')
if jax.process_index()==0:
    root.rmtree();result['scratch_deleted']=not root.exists()
print('STORAGE_TEST='+json.dumps(result),flush=True)
