"""Local test shim: the controller VM has no JAX; stub the accelerator-only imports so the pure
planning logic (transfer plan, layouts, config tripwire) can be unit-tested here. On a TPU host the
real modules import first and these stubs are never used."""
import sys,types
def _stub(name,**attrs):
    try:
        __import__(name); return
    except ImportError: pass   # only a missing module is stubbed; a broken install must surface
    m=types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name]=m
_stub('jax',devices=lambda:[],process_index=lambda:0); _stub('jax.numpy'); _stub('jax.sharding')
_stub('flax'); _stub('flax.nnx'); _stub('flax.traverse_util',flatten_dict=lambda d,**k:d,unflatten_dict=lambda d,**k:d)
_stub('memory_kind_transfer',move_memory_kind=lambda v,s:v,wrap_reshard=lambda f:f)
