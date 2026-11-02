import dataclasses,json,os,sys,tempfile,types
from pathlib import Path
import numpy as np
import jax
import gemma_intermediate_cache as c
if len(sys.argv)>1:jax.distributed.initialize(coordinator_address=sys.argv[2],num_processes=2,process_id=int(sys.argv[1]))
rank=jax.process_index()
with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)/'cache.json';key={'policy':'base-step-zero','prompts':['hello']}
    payload={'text':['answer'],'tokens':[np.array([1,106],np.int32)],'logprobs':[np.array([-.5,-np.inf],np.float32)],'logits':None,'left_padded_prompt_tokens':np.array([[0,7]],np.int32)}
    c.commit(path,key,payload);hit=c.read(path,key)
    assert hit is not None and np.array_equal(hit['logprobs'][0],payload['logprobs'][0])
    assert hit['tokens'][0].dtype==np.int32
    assert c.read(path,{'policy':'other'}) is None
    assert c.agree(key,hit)
    assert not c.agree(key,None if rank==0 else hit)
    if jax.process_count()>1:assert not c.agree(dict(key,rank=rank),hit)
    record=json.loads(path.read_text());record['payload']['text']=['corrupt'];path.write_text(json.dumps(record));assert c.read(path,key) is None
    @dataclasses.dataclass
    class Batch: tokens:object; advantages:object
    os.environ.update(GRPO_RUN_ID='test-attempt',GRPO_WORKER=str(rank))
    mesh=jax.sharding.Mesh(np.array(jax.devices()),('x',));sh=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec('x'))
    a=jax.make_array_from_callback((4,2),sh,lambda index:np.arange(8,dtype=np.int32).reshape(4,2)[index])
    opt=types.SimpleNamespace(step=np.array(0));engine=types.SimpleNamespace(actor_trainer=types.SimpleNamespace(optimizer=opt))
    c.snapshot_batches(engine,[Batch(a,a)],tmp)
    archive=next(Path(tmp).rglob('prepared/test-attempt/0.json'))
    saved=c.read(archive,dict(schema=1,run_id='test-attempt',worker=str(rank),optimizer_step=0,ordinal=0))
    assert saved[0]['tokens']['global_shape']==[4,2]
    assert len(saved[0]['tokens']['shards'])==jax.local_device_count()
print(json.dumps({'rank':rank,'passed':True,'devices':jax.device_count(),'tests':['exact-array-roundtrip','infinite-logprob','protocol-invalidation','corruption-miss','all-host-agreement','partial-host-miss','sharded-prepared-snapshot']}),flush=True)
if len(sys.argv)>1:jax.distributed.shutdown()
