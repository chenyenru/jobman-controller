import functools
import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from memory_kind_transfer import wrap_reshard


def pair(spec=P('x'), target_spec=P('x'), memory='pinned_host', target_memory='device'):
    devices=np.asarray(jax.devices())
    return (NamedSharding(Mesh(devices,('x',)),spec,memory_kind=memory),
            NamedSharding(Mesh(devices[::-1],('x',)),target_spec,memory_kind=target_memory))


def device_put(source,target,**kwargs):
    return jax.device_put(source,target)


def test_unpatched_pinned_jax_reproduces_live_failure():
    if jax.__version__!='0.11.0':pytest.skip('Regression reproduction pinned to deployed JAX')
    src,dst=pair();x=jax.device_put(np.arange(32,dtype=np.float32),src)
    with pytest.raises(jax.errors.JaxRuntimeError,match="memory kind does not match"):
        jax.device_put(x,dst)


@pytest.mark.parametrize('source_spec,target_spec',[(P('x'),P('x')),(P(),P('x')),(P('x'),P())])
@pytest.mark.parametrize('dtype',[np.float32,np.int32])
def test_transfer_preserves_values_sharding_dtype_and_source(source_spec,target_spec,dtype):
    src,dst=pair(source_spec,target_spec);expected=np.arange(32,dtype=dtype)
    x=jax.device_put(expected,src);result=wrap_reshard(device_put)({'w':x},{'w':dst})['w']
    np.testing.assert_array_equal(np.asarray(result),expected)
    np.testing.assert_array_equal(np.asarray(x),expected)
    assert result.sharding==dst and result.dtype==x.dtype and not x.is_deleted()


def test_reverse_transfer_and_noop():
    src,dst=pair(memory='device',target_memory='pinned_host')
    x=jax.device_put(np.arange(32,dtype=np.float32),src)
    y=wrap_reshard(device_put)(x,dst)
    np.testing.assert_array_equal(np.asarray(y),np.asarray(x))
    assert y.sharding==dst
    calls=[]
    def inspect(source,target,**kwargs):calls.append((source,kwargs));return source
    z=wrap_reshard(inspect)(x,src,donate_input=False)
    assert z is x and calls==[(x,{'donate_input':False})]


def test_extended_prng_and_multiple_leaves():
    src,dst=pair(P(),P());key=jax.device_put(jax.random.key(12),src)
    out=wrap_reshard(device_put)({'key':key},{'key':dst})['key']
    np.testing.assert_array_equal(jax.random.key_data(out),jax.random.key_data(key))
    assert out.dtype==key.dtype and out.sharding==dst


def test_actual_tunix_reshard_boundary_with_nnx_state():
    import ast,logging,time,types
    from pathlib import Path
    from flax import nnx
    path=Path(__file__).parent/'transfer-eval-audit-20260916/tunix__rl__reshard.py'
    tree=ast.parse(path.read_text())
    names={'_get_reshard_fn_pathwaysutils','_get_reshard_fn_jax_device_put','_get_reshard_fn','reshard_pytree'}
    source='from __future__ import annotations\n'+ast.unparse(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]))
    scope=dict(jax=jax,functools=functools,logging=logging,time=time,callback_on_ready=lambda x,*_:jax.block_until_ready(x))
    exec(compile(source,str(path),'exec'),scope)
    src,dst=pair();expected=np.arange(32,dtype=np.float32)
    state=nnx.State({'w':nnx.Param(jax.device_put(expected,src))})
    targets=jax.tree.map(lambda _:dst,state)
    result=wrap_reshard(scope['reshard_pytree'])(state,targets,donate_input=False)
    np.testing.assert_array_equal(np.asarray(result['w'][...]),expected)
    assert result['w'][...].sharding==dst
