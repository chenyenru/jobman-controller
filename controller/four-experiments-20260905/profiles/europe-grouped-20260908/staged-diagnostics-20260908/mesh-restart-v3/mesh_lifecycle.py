"""Dispose only benchmark-owned mesh samplers; never clear production JIT caches.

Use in the observed harness's finally block before production may sync actor
weights. Cleanup failures must propagate and refuse continuation. The caller's
process timeout must cover blocking device waits; this helper cannot preempt a
stuck accelerator operation. No device enumeration or initialization occurs here.
"""
from __future__ import annotations
import hashlib
from pathlib import Path

VARIANT_SHA256 = '69724bc046730d9854bbf93c2c90fd7307be414ddf660c908046ecf73253f95f'


class VariantCleanupError(RuntimeError):
    pass


def _require(condition, reason):
    if not condition:
        raise VariantCleanupError(reason)


def drain_runtime(jax_module):
    """Wait all existing live buffers and effects; do not create a fence allocation.

    Completed benchmark calls already drain outputs before NumPy materialization.
    This additional process-wide wait covers live asynchronous buffers/effects on
    error paths. A failed wait is not treated as a recoverable benchmark result.
    Unreferenced in-flight runtime work owns its execution/buffers until completion;
    clearing a Python JIT cache does not forcibly delete those buffers.
    """
    from jax._src import xla_bridge
    _require(jax_module.__version__ == '0.9.2' and xla_bridge.backends_are_initialized(),
             'Cleanup requires the already initialized pinned JAX runtime')
    arrays = jax_module.live_arrays()
    for array in arrays:
        array.block_until_ready()
    jax_module.effects_barrier()


def dispose_variants(variants, source_sampler, variant_module, *, drain=None):
    """Drain, clear four clone JIT caches, break cycles, prove source refs unchanged.

    Does not call array.delete(), mutate shared state containers, clear global JAX
    caches, or touch the source sampler's compiled functions. Memory released by the
    backend allocator need not immediately reduce the TPU memory-use counter.
    """
    _require(hashlib.sha256(Path(variant_module.__file__).read_bytes()).hexdigest() == VARIANT_SHA256,
             'Unrecognized frozen mesh variant source')
    _require(isinstance(variants, (tuple, list)) and len(variants) == 2,
             'Expected exactly two owned mesh variants')
    with variant_module._LOCK:
        _require(variant_module._ACTIVE is None, 'Cannot dispose active mesh dispatch')
        source_refs = {key: id(value) for key, value in vars(source_sampler).items()}
        source_identity = variant_module._parameter_identity(source_sampler)
        source_functions = (source_sampler._compiled_prefill_model_fn, source_sampler._compiled_decode_fn)
        samplers, owned, functions = [], [], []
        for variant in variants:
            _require(type(variant) is variant_module._MeshVariant and variant.source is source_sampler
                     and variant.sampler is not source_sampler and variant._owner_thread is None,
                     'Unexpected mesh variant ownership')
            variant._check()
            sampler = variant.sampler
            samplers.append(sampler)
            for name in ('_compiled_prefill_model_fn', '_compiled_decode_fn'):
                wrapper = getattr(sampler, name)
                _require(type(wrapper) is variant_module._OwnedJit and wrapper.variant is variant,
                         'Unexpected clone JIT ownership')
                function = wrapper.function
                _require(all(function is not item for item in source_functions)
                         and callable(getattr(function, 'clear_cache', None)),
                         'Clone cache aliases production or cannot be cleared')
                owned.append(wrapper)
                functions.append(function)
        _require(len({id(item) for item in samplers}) == 2 and len({id(item) for item in functions}) == 4,
                 'Mesh clones or compiled functions unexpectedly alias')
        # Refuse without clearing any cache when a drain fails. The harness must
        # propagate this exception instead of resuming production after an OOM.
        try:
            (drain or (lambda: drain_runtime(variant_module.jax)))()
        except BaseException as error:
            raise VariantCleanupError('Device drain failed; continuation is unsafe') from error
        cache_errors = []
        try:
            for function in functions:
                try:
                    function.clear_cache()
                except BaseException as error:
                    cache_errors.append(type(error).__name__)
        finally:
            # Assignment is critical: the state/list containers are SHARED with
            # the source sampler. Never clear those containers or delete arrays.
            for wrapper in owned:
                wrapper.function = None
                wrapper.variant = None
            for sampler in samplers:
                sampler._compiled_prefill_model_fn = None
                sampler._compiled_decode_fn = None
                sampler._model_state = None
                sampler._flattened_model_state = ()
                sampler._model_graphdef = None
            for variant in variants:
                variant.source = None
                variant.sampler = None
                variant.model_module = None
                variant.original_shard = None
                variant.shard = None
                variant.kv_module = None
                variant._disposed = True
        _require({key: id(value) for key, value in vars(source_sampler).items()} == source_refs
                 and variant_module._parameter_identity(source_sampler) == source_identity,
                 'Source sampler changed during clone disposal')
        _require(not cache_errors, 'Clone cache cleanup failed; continuation is unsafe')
        return {'disposed_variants': 2, 'cleared_clone_jit_caches': 4,
                'source_sampler_unchanged': True, 'device_drain_completed': True}
