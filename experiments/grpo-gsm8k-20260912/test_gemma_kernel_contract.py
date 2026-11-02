import ast,json,sys,types
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import gemma_kernel_contract as k
ROOT=Path(__file__).parent
AUDIT=ROOT/'kernel-settings-audit-20260916'
sys.path.insert(0,str(AUDIT))
from reproduce_routing import functions


def corrected_router():
    # Execute the routing block from the transformed real fused function.
    source=k.corrected_fused_source((AUDIT/'sources/tpu_inference.layers.common.fused_moe_gmm.py').read_text())
    tree=ast.parse(source);f=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='fused_moe_func')
    start=next(i for i,n in enumerate(f.body) if isinstance(n,ast.If) and ast.unparse(n.test).startswith("scoring_fn != 'softmax'"))
    end=next(i for i,n in enumerate(f.body[start:],start) if isinstance(n,ast.If) and ast.unparse(n.test)=='renormalize')+1
    fn=ast.parse('def corrected(gating_output, topk, dtype, scoring_fn="softmax", hash_based_topk_indices=None, expert_score_correction_bias=None, renormalize=True):\n pass').body[0]
    fn.body=f.body[start:end]+ast.parse('return topk_weights, topk_indices').body
    ns={'_gemma_actor_routing':k.actor_routing,'envs':types.SimpleNamespace(MOE_APPROX_TOPK=False,FORCE_MOE_RANDOM_ROUTING=False)}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'<corrected native routing>','exec'),ns)
    return ns['corrected']

@pytest.mark.parametrize('scale',[.01,1.,20.])
def test_corrected_routing_matches_actual_actor_exactly(scale):
    actor,native=functions();fixed=corrected_router()
    x=jnp.asarray(np.random.default_rng(42).normal(scale=scale,size=(256,128)),jnp.bfloat16)
    a,ai=actor(x);b,bi=fixed(x,8,jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(ai),np.asarray(bi))
    np.testing.assert_array_equal(np.asarray(a),np.asarray(b))
    if scale==.01:
        _,old=native(x,8)
        assert np.any(np.sort(np.asarray(ai),axis=-1)!=np.sort(np.asarray(old),axis=-1))


def test_exact_ties_and_unsupported_routing():
    actor,_=functions();fixed=corrected_router();x=jnp.zeros((16,128),jnp.bfloat16)
    for a,b in zip(actor(x),fixed(x,8,jnp.bfloat16)):np.testing.assert_array_equal(np.asarray(a),np.asarray(b))
    with pytest.raises(ValueError,match='override'):fixed(x,8,jnp.bfloat16,scoring_fn='sigmoid')

@pytest.mark.parametrize('name',k.DISABLED_ENV)
def test_rejects_semantics_changing_environment(name):
    with pytest.raises(ValueError,match='override'):k.validate_environment({name:'1'})
    k.validate_environment({name:'0'})


def configs():
    a=json.loads((ROOT/'east5-v6e32-validation/r3-failure/resolved-trainer.json').read_text())
    b=dict(a,attention='vllm_rpa',enable_dp_attention=True,prefuse_moe_weights=True,padded_base_moe_mlp_dim=1024,global_num_kv_heads=8)
    hf=json.loads(Path('/home/rebecca/gemma4-26b-gsm8k-20260911/model-assets/config.json').read_text())
    hf=hf.get('text_config',hf)
    mesh=dict(data=1,attn_dp=1,attn_dp_expert=4,expert=4,model=2,dcp=1,pcp=1)
    return a,b,hf,mesh


def test_kernel_contract_checks_semantics_and_actual_geometry():
    a,b,hf,mesh=configs();assert k.validate_effective(a,b,hf,mesh)['kernel_expert_shards']==32
    for key,bad in [('sliding_window_size',512),('global_head_dim',256),('float32_gate_logits',True),('final_logits_soft_cap',0.)]:
        with pytest.raises(ValueError,match='semantic'):k.validate_effective(a,dict(b,**{key:bad}),hf,mesh)
    with pytest.raises(ValueError,match='KV expansion'):k.validate_effective(a,dict(b,global_num_kv_heads=32),hf,mesh)
    with pytest.raises(ValueError,match='pattern'):k.validate_effective(a,b,dict(hf,layer_types=['full_attention']*30),mesh)
    with pytest.raises(ValueError,match='mesh'):k.validate_effective(a,b,hf,dict(mesh,model=1))


def test_actual_attention_call_preserves_window_scale_and_cache_writes(monkeypatch):
    tree=ast.parse((AUDIT/'sources/maxtext.layers.attentions.py').read_text());method=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='forward_serve_vllm')
    ns={'jnp':jnp,'AttentionType':types.SimpleNamespace(LOCAL_SLIDING='local')}
    exec('from __future__ import annotations\n'+ast.unparse(ast.Module(body=[method],type_ignores=[])),ns)
    calls=[];module=types.ModuleType('tpu_inference.layers.common.attention_interface')
    def rpa(*args,**kw):calls.append((args,kw));return args[1],args[4]
    module.sharded_ragged_paged_attention=rpa;monkeypatch.setitem(sys.modules,module.__name__,module)
    for kind,dim,window in [('local',256,1024),('global',512,None)]:
        obj=types.SimpleNamespace(config=types.SimpleNamespace(attention='vllm_rpa',sliding_window_size=1024),dtype=jnp.bfloat16,attention_type=kind,share_kv_layer=False,mesh='mesh',sinks=None)
        metadata=types.SimpleNamespace(seq_lens='seq',block_tables='blocks',query_start_loc='starts',request_distribution='distribution')
        q=jnp.zeros((1,1,16,dim));v=jnp.zeros((1,1,8,dim))
        ns['forward_serve_vllm'](obj,q,v,v,'cache',metadata)
        args,kw=calls[-1];assert args[10]==1.0 and args[11]==window and args[1].shape==(1,16,dim)
        assert args[6]=='blocks' and kw['update_kv_cache'] is True


def test_window_boundary_matches_splash_mask():
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask as masks
    size=1280;mask=masks.CausalMask((size,size)) & masks.LocalMask((size,size),(1023,1024),offset=0)
    q=np.array([0,1023,1024,1279])[:,None];cols=np.arange(size)[None,:]
    # RPA v3 predicate includes exactly the most recent 1024 tokens.
    expected=(cols<=q)&(q-1024<cols)
    actual=np.asarray(mask[:,:])[q[:,0]]
    np.testing.assert_array_equal(actual,expected)


def test_install_binds_private_kernel_without_changing_native_module(monkeypatch,tmp_path):
    import typing
    from flax import nnx
    fpath=AUDIT/'sources/tpu_inference.layers.common.fused_moe_gmm.py'
    mpath=AUDIT/'sources/maxtext.layers.moe.py'
    fnode=next(n for n in ast.parse(fpath.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='fused_moe_func')
    fnode.decorator_list=[]
    ns={'jax':jax,'jnp':jnp,'Mesh':object,'Literal':typing.Literal}
    exec(compile(ast.Module(body=[fnode],type_ignores=[]),str(fpath),'exec'),ns)
    native=ns['fused_moe_func']
    mnode=next(n for n in ast.walk(ast.parse(mpath.read_text())) if isinstance(n,ast.FunctionDef) and n.name=='fused_moe_matmul')
    ms={'jax':jax,'jnp':jnp,'nnx':nnx,'ctypes':types.SimpleNamespace(DecoderBlockType=types.SimpleNamespace(LLAMA4='llama4',GEMMA4='gemma4'))}
    exec(compile(ast.Module(body=[mnode],type_ignores=[]),str(mpath),'exec'),ms)
    original=ms['fused_moe_matmul'];cls=type('RoutedMoE',(),{'fused_moe_matmul':original})
    def module(name,**kw):
        obj=types.ModuleType(name);obj.__dict__.update(kw);monkeypatch.setitem(sys.modules,name,obj);return obj
    fm=module('tpu_inference.layers.common.fused_moe_gmm',__file__=str(fpath),fused_moe_func=native)
    mm=module('maxtext.layers.moe',__file__=str(mpath),RoutedMoE=cls)
    module('maxtext.layers',moe=mm);module('tpu_inference.layers.common',fused_moe_gmm=fm)
    module('tpu_inference.layers.common.sharding',ShardingAxisName=types.SimpleNamespace(EXPERT=('model','expert')))
    module('tpu_inference.utils',get_mesh_shape_product=lambda *args:32)
    monkeypatch.setenv('GEMMA_V6E32_SMOKE','1')
    for key in k.DISABLED_ENV:monkeypatch.delenv(key,raising=False)
    k.install(tmp_path)
    assert fm.fused_moe_func is native and cls.fused_moe_matmul.__wrapped__ is original
    corrected=__import__('inspect').getclosurevars(cls.fused_moe_matmul).nonlocals['corrected']
    assert callable(corrected.__globals__['_gemma_fused_kernel'])
    seen={}
    def consumer(**kw):seen.update(kw);return kw['hidden_states']
    corrected.__globals__['_gemma_fused_kernel']=consumer
    obj=cls();obj.config=types.SimpleNamespace(model_name='gemma4-26b',mlp_activations=['gelu','linear'],routed_score_func='',norm_topk_prob=True,decoder_block='gemma4');obj.num_experts=128;obj.num_experts_per_tok=8;obj.mesh='mesh'
    x=jnp.ones((16,1,3));logits=jnp.zeros((16,1,128))
    out,_,_=obj.fused_moe_matmul(x,logits,jnp.zeros((128,1024,3)),fused_kernel=jnp.zeros((128,3,2048)))
    assert out.shape==x.shape and seen['use_ep'] and seen['activation']=='gelu'
    assert (tmp_path/'effective-fused-kernel.py').exists()


def test_backward_attention_tiles_checked_before_launch():
    from gemma_v6e32_train_entry import validate_config
    actor,_,_,_=configs();validate_config(actor,32,32,'us-east5')
    for key in ('sa_block_q_dkv','local_sa_block_kv_dq'):
        with pytest.raises(ValueError,match='tiles'):validate_config(dict(actor,**{key:512}),32,32,'us-east5')


@pytest.mark.parametrize('groups,dtype,mode,allowed',[(1,'torch.bfloat16','raw_logprobs',True),(2,'torch.bfloat16','raw_logprobs',False),(1,'torch.float32','raw_logprobs',False),(1,'torch.bfloat16','processed_logprobs',False)])
def test_backend_contract_uses_actual_torch_cache_dtype(groups,dtype,mode,allowed):
    if allowed:assert k.validate_backend(groups,dtype,mode)['kv_cache_dtype']=='bfloat16'
    else:
        with pytest.raises(ValueError):k.validate_backend(groups,dtype,mode)
