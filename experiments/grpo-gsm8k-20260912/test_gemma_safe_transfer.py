import ast
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from jax.sharding import Mesh,NamedSharding,PartitionSpec as P
import gemma_safe_transfer as g


def mesh(reverse=False):
    ds=np.asarray(jax.devices());ds=ds[::-1] if reverse else ds
    return Mesh(ds,('tp',))

def arr(shape,spec=P(),reverse=False,host=False,offset=0):
    data=np.arange(np.prod(shape),dtype=np.float32).reshape(shape)+offset
    s=NamedSharding(mesh(reverse),spec,memory_kind='pinned_host' if host else 'device')
    return jax.device_put(data,s)

@pytest.mark.parametrize('missing',['embedding','norm'])
def test_full_coverage_before_mutation(missing):
    src={(name,):arr((4,)) for name in ['embedding','norm']}
    dst={k:v for k,v in src.items()};del src[(missing,)]
    with pytest.raises(ValueError,match='Missing rollout parameter'):g.plan_transfer(src,dst,{})
    assert all(not x.is_deleted() for x in dst.values())

@pytest.mark.parametrize('key',[('embedding',),('decoder','layers_0','wrong')])
def test_no_arbitrary_shape_repeat(key):
    with pytest.raises(ValueError,match='Unapproved parameter shape change'):
        g.plan_transfer({key:arr((2,))},{key:arr((4,))},{})


def test_explicit_kv_repeat():
    key=('decoder','layers_0','key','kernel');x=arr((2,4),host=True)
    target=arr((2,8));p=g.plan_transfer({key:x},{key:target},{key:P('embed','kv_heads')})[0]
    got=g.transform([x],target,p['rule'],p['axis'])
    np.testing.assert_array_equal(np.asarray(got),np.repeat(np.asarray(x),2,axis=1))
    assert not x.is_deleted()


def test_fusion_matches_pinned_native_loader():
    path=Path(__file__).parent/'transfer-eval-audit-20260916/src__maxtext__utils__model_creation_utils.py'
    tree=ast.parse(path.read_text());scope={'jax':jax,'jnp':jnp}
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in {'_fuse_moe_weights','_partition_size'}]
    exec('from __future__ import annotations\n'+ast.unparse(ast.Module(body=nodes,type_ignores=[])),scope)
    a=arr((2,3,704),host=True);b=arr((2,3,704),offset=10000,host=True)
    target=arr((2,3,2048),P(None,None,'tp'),reverse=True)
    got=g.transform([a,b],target,'moe_fuse',2)
    want=scope['_fuse_moe_weights']({'wi_0':jax.device_put(np.asarray(a)),'wi_1':jax.device_put(np.asarray(b))},{'wi':target})['wi']
    np.testing.assert_array_equal(np.asarray(got),np.asarray(want))
    # Verify padded down-projection lines up with each fused gate/up shard.
    w=arr((2,704,3),host=True);wt=arr((2,1024,3),P(None,'tp',None))
    down=g.transform([w],wt,'moe_pad',1)
    n=len(jax.devices());chunks=np.split(np.asarray(w),n,axis=1)
    expected=np.concatenate([np.pad(c,((0,0),(0,(1024-704)//n),(0,0))) for c in chunks],axis=1)
    np.testing.assert_array_equal(np.asarray(down),expected)


def test_real_nnx_transfer_reordered_memory_and_aliases():
    embedding=arr((32,),P('tp'),host=True);norm=arr((32,),P('tp'),host=True,offset=100)
    src=nnx.State({'base':{'embedding':nnx.Param(embedding),'norm':nnx.Param(norm)}})
    # A target may alias an actor leaf (tied embedding).
    dst=nnx.State({'model':{'embedding':nnx.Param(embedding),'norm':nnx.Param(arr((32,),P('tp'),reverse=True))}})
    old_norm=dst['model']['norm'][...]
    g.transfer(src,dst,jax.device_put,delete_dst_buffers=True)
    np.testing.assert_array_equal(np.asarray(dst['model']['embedding'][...]),np.asarray(embedding))
    np.testing.assert_array_equal(np.asarray(dst['model']['norm'][...]),np.asarray(norm))
    assert not embedding.is_deleted() and not norm.is_deleted() and old_norm.is_deleted()
    assert dst['model']['norm'][...].sharding==NamedSharding(mesh(True),P('tp'))


@pytest.mark.parametrize('mesh_shape',[(2,2),(1,4)])
def test_ep_consumer_preserves_expert_function_with_tp_stored_weights(mesh_shape):
    # Reproduce the actual kernel boundary: EP shards only experts, gathering
    # the TP-stored MLP dimension before splitting gate/up at its midpoint.
    devices=np.asarray(jax.devices())
    assert len(devices)>=4
    m=Mesh(devices[:4].reshape(mesh_shape),('attn_dp_expert','model'))
    rng=np.random.default_rng(7)
    a=jnp.asarray(rng.normal(size=(4,3,704)).astype(np.float32)/8)
    b=jnp.asarray(rng.normal(size=(4,3,704)).astype(np.float32)/8)
    w=jnp.asarray(rng.normal(size=(4,704,3)).astype(np.float32)/8)
    x=jnp.asarray(rng.normal(size=(4,2,3)).astype(np.float32))
    wi=jax.device_put(np.zeros((4,3,2048),np.float32),NamedSharding(m,P('attn_dp_expert',None,'model')))
    wo=jax.device_put(np.zeros((4,1024,3),np.float32),NamedSharding(m,P('attn_dp_expert','model',None)))
    def consume(fused,down):
        gate,up=jnp.split(fused,2,axis=-1)
        return (jax.nn.gelu(x@gate)*(x@up))@down
    reference=(jax.nn.gelu(x@a)*(x@b))@w
    fixed=consume(g.transform([a,b],wi,'moe_fuse',2),g.transform([w],wo,'moe_pad',1))
    np.testing.assert_allclose(np.asarray(fixed),np.asarray(reference),atol=2e-5,rtol=2e-5)
    # The former transfer agrees with native checkpoint packing but fails
    # against the EP consumer; keep this negative control to catch regression.
    old_wi=jnp.concatenate([g.pad_chunks(v,2,1024,mesh_shape[1]) for v in (a,b)],axis=3).reshape(wi.shape)
    old_wo=g.pad_chunks(w,1,1024,mesh_shape[1]).reshape(wo.shape)
    assert float(jnp.max(jnp.abs(consume(old_wi,old_wo)-reference)))>0.1


@pytest.mark.parametrize('layer',[5,11,17,23,29])
@pytest.mark.parametrize('projection',['key','value'])
def test_mapped_global_kv_metadata(layer,projection):
    from types import SimpleNamespace
    key=('decoder',f'layers_{layer}','self_attention',projection,'kernel')
    src=SimpleNamespace(shape=(2816,2,512),dtype=jnp.bfloat16)
    dst=SimpleNamespace(shape=(2816,8,512),dtype=jnp.bfloat16)
    axes=P(('fsdp','fsdp_transpose','context','expert'),
           ('tensor','tensor_sequence','autoregressive'),None)
    item=g.plan_transfer({key:src},{key:dst},{key:axes})[0]
    assert item['rule']=='kv_repeat' and item['axis']==1


@pytest.mark.parametrize('change',['layer','projection','embed','head_dim','heads','axes'])
def test_mapped_kv_rejects_unapproved_geometry(change):
    from types import SimpleNamespace
    key=('decoder','layers_11','self_attention','key','kernel')
    source=(2816,2,512);target=(2816,8,512)
    axes=P(('fsdp','fsdp_transpose','context','expert'),
           ('tensor','tensor_sequence','autoregressive'),None)
    if change=='layer':key=('decoder','layers_10','self_attention','key','kernel')
    if change=='projection':key=('decoder','layers_11','self_attention','query','kernel')
    if change=='embed':source=(128,2,512);target=(128,8,512)
    if change=='head_dim':source=(2816,2,256);target=(2816,8,256)
    if change=='heads':target=(2816,16,512)
    if change=='axes':axes=P(('tensor',),('expert',),None)
    with pytest.raises(ValueError,match='Unapproved parameter shape change'):
        g.plan_transfer({key:SimpleNamespace(shape=source,dtype=jnp.bfloat16)},
                        {key:SimpleNamespace(shape=target,dtype=jnp.bfloat16)},{key:axes})


def test_global_kv_fourfold_repeat_head_order():
    x=arr((2,2,4),host=True)
    target=arr((2,8,4))
    got=g.transform([x],target,'kv_repeat',1)
    np.testing.assert_array_equal(np.asarray(got),np.asarray(x)[:,[0,0,0,0,1,1,1,1],:])
