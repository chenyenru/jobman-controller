"""Eight-device regressions: resolved profile, real mesh parser and expert math."""
import ast
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS
import dataclasses
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import gemma_safe_transfer as transfer
import gemma_kernel_contract as kernel
from gemma_v6e32_train_entry import validate_config

ROOT=Path(__file__).parent

def test_resolved_eight_device_profile_rejects_old_converter_and_wrong_axes():
    config=json.loads((ROOT/'host-offload-validation/runtime-resolved-config.r6.json').read_text())
    with pytest.raises(ValueError,match='use_weight_converter'):
        validate_config(config,8,8,'us-east5',8)
    config['use_weight_converter']=False
    validate_config(config,8,8,'us-east5',8)
    for name,bad in [('rollout_tensor_parallelism',4),('rollout_expert_parallelism',2),('rollout_data_parallelism',2),('ici_fsdp_parallelism',2),('train_micro_batch_size',2)]:
        with pytest.raises(ValueError,match=name):validate_config(dict(config,**{name:bad}),8,8,'us-east5',8)


def test_real_tpu_inference_parser_produces_compound_ep8_mesh():
    path=ROOT/'kernel-settings-audit-20260916/sources/tpu_inference.layers.common.sharding.py'
    tree=ast.parse(path.read_text())
    nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in {'ShardingStrategy','ShardingConfigManager'}]
    ns=dict(dataclass=dataclasses.dataclass,asdict=dataclasses.asdict,math=math,jnp=jnp,
            envs=NS(TPU_MULTIPROCESS_DP=False,USE_BATCHED_RPA_KERNEL=False,USE_BATCHED_RPA_SEQ_ON_LANE=False,NEW_MODEL_DESIGN=True),
            utils=NS(get_jax_dtype_from_str_dtype=lambda _:jnp.bfloat16))
    exec('from __future__ import annotations\n'+ast.unparse(ast.Module(body=nodes,type_ignores=[])),ns)
    cfg=NS(additional_config={'sharding':{'sharding_strategy':{'expert_parallelism':4,'enable_dp_attention':True,'device_indexes':[0,1,2,3,7,6,5,4]}}},
           parallel_config=NS(tensor_parallel_size=2,data_parallel_size=1,decode_context_parallel_size=1,prefill_context_parallel_size=1),
           model_config=NS(use_mla=False,get_total_num_kv_heads=lambda:8,get_head_size=lambda:256,dtype='bfloat16'),
           cache_config=NS(cache_dtype='auto'),lora_config=None)
    result=ns['ShardingConfigManager'].from_vllm_config(cfg)
    assert result.total_devices==8 and result.tp_size==2 and result.expert_size==4
    assert result.attn_dp_expert_size==result.attn_dp_size==result.model_dp_size==1
    from test_gemma_kernel_contract import configs
    a,b,hf,mesh=configs();a=dict(a,rollout_expert_parallelism=4)
    mesh=dict(mesh,attn_dp_expert=1)
    proof=kernel.validate_effective(a,b,hf,mesh)
    assert proof['kernel_expert_shards']==8 and proof['attention_batch_shards']==1
    with pytest.raises(ValueError,match='mesh'):kernel.validate_effective(a,b,hf,dict(mesh,expert=2,model=4))


@pytest.mark.parametrize('order',[[0,1,2,3,7,6,5,4],[7,3,6,2,5,1,4,0]])
def test_real_transfer_preserves_expert_function_across_device_order_and_update(order):
    devices=np.array(jax.devices())
    assert len(devices)==8
    actor_mesh=Mesh(devices.reshape(4,2),('fsdp','tp'))
    rollout_mesh=Mesh(devices[order].reshape(1,1,1,4,2,1,1),('data','attn_dp','attn_dp_expert','expert','model','dcp','pcp'))
    rng=np.random.default_rng(101)
    shapes={'wi_0':(8,4,704),'wi_1':(8,4,704),'wo':(8,704,4)}
    source={name:jax.device_put(rng.normal(0,.08,shape).astype('float32'),NamedSharding(actor_mesh,P('fsdp',None,'tp'))) for name,shape in shapes.items()}
    actor=nnx.State({'base':{'moe_block':{k:nnx.Param(v) for k,v in source.items()}}})
    wi=NamedSharding(rollout_mesh,P(('attn_dp_expert','expert'),None,'model'))
    wo=NamedSharding(rollout_mesh,P(('attn_dp_expert','expert'),'model',None))
    rollout=nnx.State({'model':{'moe_block':{
        'wi':nnx.Param(jax.device_put(np.zeros((8,4,2048),np.float32),wi)),
        'wo':nnx.Param(jax.device_put(np.zeros((8,1024,4),np.float32),wo))}}})
    x=rng.normal(size=(8,2,4)).astype('float32')
    for update in (False,True):
        if update:
            # Distinct nonuniform updates catch stale weights or expert permutation.
            for k in shapes:
                old=actor['base']['moe_block'][k][...]
                value=np.asarray(old)+rng.normal(0,.01,old.shape).astype('float32')
                actor['base']['moe_block'][k][...]=jax.device_put(value,old.sharding)
        snapshot={k:np.asarray(v[...]).copy() for k,v in actor['base']['moe_block'].items()}
        transfer.transfer(actor,rollout,jax.device_put,delete_dst_buffers=True)
        fused=np.asarray(rollout['model']['moe_block']['wi'][...]);down=np.asarray(rollout['model']['moe_block']['wo'][...])
        gate,up=np.split(fused,2,axis=-1)
        got=(np.asarray(jax.nn.gelu(x@gate))*(x@up))@down
        want=(np.asarray(jax.nn.gelu(x@snapshot['wi_0']))*(x@snapshot['wi_1']))@snapshot['wo']
        np.testing.assert_allclose(got,want,atol=2e-5,rtol=2e-5)
        for k,v in snapshot.items():np.testing.assert_array_equal(np.asarray(actor['base']['moe_block'][k][...]),v)
        assert rollout['model']['moe_block']['wi'][...].sharding==wi
        assert rollout['model']['moe_block']['wo'][...].sharding==wo
