"""Actual 32-chip collective plus same-region full-pytree save/upload/restore."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
import jax
import numpy as np
import orbax.checkpoint as ocp
from jax.experimental import multihost_utils
from jax.sharding import Mesh,NamedSharding,PartitionSpec as P
from google.cloud import storage
import checkpoint_archive as archive
from qwen3vl.runtime import initialize_jax_distributed

parser=argparse.ArgumentParser()
parser.add_argument('--restore-validation',action='store_true')
args=parser.parse_args()
initialize_jax_distributed()
rank=jax.process_index()
physical=int(os.environ['JAX_PROCESS_ID'])
primary=physical==0
print(f'DISTRIBUTED_MAPPING physical={physical} jax_rank={rank}',flush=True)
assert jax.process_count()==8 and jax.local_device_count()==4 and jax.device_count()==32
assert archive.region()=='us-east5'
shared=Path(os.environ['GEO3K_SHARED'])
prefix=os.environ['CHECKPOINT_PREFIX']


def primary_action(fn):
    error=0
    if primary:
        try:fn()
        except Exception as exc:
            error=1; print('STORAGE_ACTION_FAILED '+repr(exc),flush=True)
    failed=multihost_utils.broadcast_one_to_all(np.asarray(error,dtype=np.int32),is_source=primary)
    if int(failed): raise RuntimeError('same-region storage action failed on process 0')


if args.restore_validation:
    primary_action(lambda:archive.restore(SimpleNamespace(directory=shared/'validation-restored',
        step=1,bucket='rebecca_east5',prefix=prefix+'/validation'),storage.Client()))
    print('VALIDATION_CHECKPOINT_DOWNLOADED worker='+str(rank),flush=True)
else:
    gathered=multihost_utils.process_allgather(np.asarray(rank,dtype=np.int32),tiled=False)
    assert sorted(int(i) for i in np.asarray(gathered).reshape(-1))==list(range(8))
    mesh=Mesh(np.asarray(jax.devices()).reshape(8,4),('fsdp','tp'))
    sharding=NamedSharding(mesh,P('fsdp',None))
    value=jax.make_array_from_process_local_data(sharding,np.full((4,8),rank,dtype=np.float32),(32,8))
    tree={'model':{'weights':value},'optimizer':{'momentum':value,'step':np.asarray(1)},
          'total_updates':np.asarray(1),'rollout_step':np.asarray(1)}
    directory=shared/'storage-preflight'
    manager=ocp.CheckpointManager(directory,options=ocp.CheckpointManagerOptions(max_to_keep=1))
    manager.save(1,args=ocp.args.PyTreeSave(item=tree),force=True,
        custom_metadata={'qwen3vl_full_state_schema_version':1,'total_updates':1,'optimizer_step':1,'rollout_step':1})
    manager.wait_until_finished();manager.close()
    multihost_utils.sync_global_devices('storage-preflight-all-shards-committed')
    def publish_restore():
        client=storage.Client()
        receipt=archive.publish(SimpleNamespace(directory=directory,step=1,bucket='rebecca_east5',prefix=prefix+'/storage-preflight'),client)
        archive.restore(SimpleNamespace(directory=shared/'storage-preflight-restored',step=1,bucket='rebecca_east5',prefix=prefix+'/storage-preflight'),client)
        print('DURABLE_PREFLIGHT_RECEIPT='+json.dumps(receipt),flush=True)
    primary_action(publish_restore)
    restored_manager=ocp.CheckpointManager(shared/'storage-preflight-restored')
    restored=restored_manager.restore(1,args=ocp.args.PyTreeRestore(item=tree,
        restore_args=ocp.checkpoint_utils.construct_restore_args(target=tree)))
    restored_manager.close()
    for key in ('model','optimizer'):
        name='weights' if key=='model' else 'momentum'
        for expected,actual in zip(value.addressable_shards,restored[key][name].addressable_shards):
            assert np.array_equal(np.asarray(expected.data),np.asarray(actual.data))
    assert int(restored['total_updates'])==1 and int(restored['rollout_step'])==1
    multihost_utils.sync_global_devices('full-eight-host-storage-roundtrip-verified')
    print('MULTIHOST_STORAGE_PREFLIGHT_PASSED worker='+str(rank),flush=True)
jax.distributed.shutdown()
