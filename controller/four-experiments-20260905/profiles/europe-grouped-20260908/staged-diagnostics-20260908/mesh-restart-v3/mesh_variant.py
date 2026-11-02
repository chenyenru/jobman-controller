"""STAGED ONLY: serialized, clone-owned mesh-only sampler comparisons.

Use only within a synchronous adapter benchmark gate, with no other Python
thread tracing/dispatching model calls. A local lock serializes these variants;
it cannot fence unrelated training code. No installation, cloud, or model load.
"""
from __future__ import annotations

import ast
import contextlib
import copy
import hashlib
import inspect
from pathlib import Path
import threading

import jax

from build_mesh_overlay import BASE_MODEL_SHA, KV_MODEL_SHA, SAMPLER_SHA, OLD_SHARD, NEW_SHARD

_LOCK = threading.RLock()
_ACTIVE = None


def _ready(tree):
    for leaf in jax.tree.leaves(tree):
        block = getattr(leaf, 'block_until_ready', None)
        if block is not None:
            block()


def _parameter_identity(sampler):
    leaves = sampler._flattened_model_state
    return (id(leaves), tuple((id(value), id(getattr(value, 'value', value))) for value in leaves), id(sampler._model_graphdef),
            id(sampler._config), sampler._cache_size)


class _OwnedJit:
    """Guard every trace/execution; never expose an unguarded cached callable."""
    def __init__(self, variant, function, *, decode):
        self.variant = variant
        self.function = jax.jit(function)
        self.decode = decode

    def __call__(self, *args):
        owner = self.variant
        if (_ACTIVE is not owner or threading.get_ident() != owner._owner_thread
                or owner.model_module.shard is not owner.shard
                or (owner.kv_module is not None and owner.kv_module.FAST_PATH is not False)):
            raise RuntimeError('Variant JIT invoked outside its exact guarded trace context')
        context = (jax.set_mesh(owner.sampler._prefill_mesh)
                   if self.decode and owner.fixed and owner.sampler._prefill_mesh is not None
                   else contextlib.nullcontext())
        with context:
            return self.function(*args)


class _MeshVariant:
    def __init__(self, source_sampler, model_module, original_shard, candidate_shard,
                 *, fixed, kv_module=None):
        self.source = source_sampler
        self.model_module = model_module
        self.original_shard = original_shard
        self.shard = candidate_shard if fixed else original_shard
        self.fixed = fixed
        self.kv_module = kv_module
        self.identity = _parameter_identity(source_sampler)
        # Share immutable parameter arrays/graph; each shallow clone receives
        # independent self-bound compiled functions and independent sample states.
        self.sampler = copy.copy(source_sampler)
        self.sampler._compiled_prefill_model_fn = _OwnedJit(self, self.sampler._prefill_model_fn, decode=False)
        self.sampler._compiled_decode_fn = _OwnedJit(self, self.sampler._decode_fn, decode=True)
        self._owner_thread = None

    def _check(self):
        if (_parameter_identity(self.source) != self.identity
                or _parameter_identity(self.sampler) != self.identity):
            raise RuntimeError('Rollout parameter/graph identity changed during mesh benchmark')
        if self.model_module.shard is not self.original_shard:
            raise RuntimeError('Global model.shard changed outside the benchmark fence')

    def run(self, function, *args, **kwargs):
        """Call function(clone,*args), fully drain its result, restore globals.

        All preparation, decode and finalization must enter via run(), including
        warmups and replays. Do not call clone JITs directly or mix states from
        separate variants. Fresh compile-triggering shapes also stay guarded.
        """
        global _ACTIVE
        with _LOCK:
            if _ACTIVE is not None:
                raise RuntimeError('Nested or concurrent mesh variant is refused')
            self._check()
            self._owner_thread = threading.get_ident()
            old_fast = None if self.kv_module is None else self.kv_module.FAST_PATH
            if self.kv_module is not None and type(old_fast) is not bool:
                raise RuntimeError('Unexpected KV selector')
            _ACTIVE = self
            self.model_module.shard = self.shard
            if self.kv_module is not None:
                self.kv_module.FAST_PATH = False
            try:
                result = function(self.sampler, *args, **kwargs)
                _ready(result)
                if (self.model_module.shard is not self.shard
                        or (self.kv_module is not None and self.kv_module.FAST_PATH is not False)):
                    raise RuntimeError('Benchmark changed isolated mesh/KV binding')
                if (_parameter_identity(self.source) != self.identity
                        or _parameter_identity(self.sampler) != self.identity):
                    raise RuntimeError('Benchmark changed rollout model/parameter identity')
                return result
            finally:
                # Restore on compilation, execution, result drain or user errors.
                self.model_module.shard = self.original_shard
                if self.kv_module is not None:
                    self.kv_module.FAST_PATH = old_fast
                _ACTIVE = None
                self._owner_thread = None

    def generate(self, **request):
        # Bypasses runtime.generate_in_chunks and grouped dispatch entirely.
        return self.run(lambda sampler: sampler.generate_with_tokens(**request))


def make_mesh_variants(source_sampler, model_module, sampler_module, *, kv_module=None):
    """Guard original source files, clone once, return baseline and candidate.

    This refuses the installed sampler overlay: sampler_phases must keep its
    original exact file hash while the benchmark isolates mesh effects.
    """
    model_path = Path(model_module.__file__)
    sampler_path = Path(sampler_module.__file__)
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if (model_sha not in {BASE_MODEL_SHA, KV_MODEL_SHA}
            or hashlib.sha256(sampler_path.read_bytes()).hexdigest() != SAMPLER_SHA
            or inspect.getsource(model_module.shard) != OLD_SHARD
            or source_sampler.__class__ is not sampler_module.Qwen3VLSampler):
        raise RuntimeError('Unrecognized original model/sampler provenance')
    if model_sha == KV_MODEL_SHA:
        if kv_module is None or model_module.update_kv_cache is not kv_module.update_kv_cache:
            raise RuntimeError('Exact existing KV implementation must be supplied for isolation')
    elif kv_module is not None:
        raise RuntimeError('Unexpected KV hook for base model')
    namespace = dict(vars(model_module))
    node = ast.parse(NEW_SHARD).body[0]
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<staged-mesh-shard>', 'exec'), namespace)
    candidate_shard = namespace['shard']
    original = model_module.shard
    variants = tuple(_MeshVariant(source_sampler, model_module, original, candidate_shard,
        fixed=fixed, kv_module=kv_module) for fixed in (False, True))
    callables = [variant.sampler._compiled_prefill_model_fn for variant in variants]
    callables += [variant.sampler._compiled_decode_fn for variant in variants]
    if len({id(value.function) for value in callables}) != 4:
        raise RuntimeError('Mesh variants unexpectedly share compiled callables')
    return variants
