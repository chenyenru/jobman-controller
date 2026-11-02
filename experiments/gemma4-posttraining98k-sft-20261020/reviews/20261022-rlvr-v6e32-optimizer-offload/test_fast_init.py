"""CPU tests of gemma_bounded_init's fast cold start with the runtime's real JAX 0.11.0 / Flax 0.12.8.

Run: XLA_FLAGS=--xla_force_host_platform_device_count=4 <venv with jax[cpu]==0.11.0 flax==0.12.8>/bin/python -m pytest -q
     tests/test_fast_init.py --run-dir <run dir>   (default: run A)
"""
import os
import sys
import types
from pathlib import Path

import pytest

RUN = Path(os.environ.get('FAST_INIT_RUN_DIR', '/home/rebecca/grpo-gsm8k-20260912/pt98k-sft309-rlvr-beta0-20261020'))
jax = pytest.importorskip('jax')
if not hasattr(jax, 'jit'):
    pytest.skip('needs real JAX', allow_module_level=True)
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

# gemma_bounded_init imports maxtext only for the default named_sharding (passed explicitly here) and in install().
sys.modules.setdefault('maxtext', types.ModuleType('maxtext'))
sys.modules.setdefault('maxtext.utils', types.ModuleType('maxtext.utils'))
sys.modules.setdefault('maxtext.utils.maxtext_utils_nnx', types.ModuleType('maxtext.utils.maxtext_utils_nnx'))
sys.path.insert(0, str(RUN))
import gemma_bounded_init as B   # noqa: E402


class Layer(nnx.Module):
    def __init__(self, rngs):
        self.wi = nnx.Param(jax.random.normal(rngs.params(), (8, 16)))
        self.norm = nnx.Param(jnp.ones((16,)) + jax.random.uniform(rngs.params(), (16,)))
        self.cache = nnx.Cache(jax.random.uniform(rngs.params(), (4,)))   # runtime state: never zero-filled


class Toy(nnx.Module):
    def __init__(self, rngs):
        self.embedding = nnx.Param(jax.random.normal(rngs.params(), (32, 8)))
        self.layers_0 = Layer(rngs)
        self.layers_1 = Layer(rngs)
        self.custom_linear = nnx.Param(jax.random.normal(rngs.params(), (4, 4)))
        self.rngs = nnx.Rngs(dropout=7)   # RNG state: exact


def arr(v):
    return np.asarray(jax.random.key_data(v)) if jnp.issubdtype(v.dtype, jax.dtypes.prng_key) else np.asarray(v)


def init_fn():
    return Toy(nnx.Rngs(params=0))


@pytest.fixture
def setup():
    devices = np.array(jax.devices()[:4])
    mesh = Mesh(devices, ('fsdp',))
    abstract = nnx.eval_shape(init_fn)
    _, state = nnx.split(abstract)
    sharding = jax.tree.map(lambda leaf: NamedSharding(mesh, P()), state)
    reference = {'/'.join(B._path_names(p)): arr(v) for p, v in jax.tree_util.tree_flatten_with_path(nnx.state(init_fn()))[0]}
    return abstract, mesh, sharding, reference


def values(model):
    return {'/'.join(B._path_names(p)): arr(v) for p, v in jax.tree_util.tree_flatten_with_path(nnx.state(model))[0]}


def test_exact_mode_is_bit_identical(setup, capsys):
    abstract, mesh, sharding, reference = setup
    got = values(B.create_bounded(abstract, init_fn, mesh, sharding, max_group_bytes=256))
    assert got.keys() == reference.keys()
    for k in reference:
        np.testing.assert_array_equal(got[k], reference[k], err_msg=k)
    assert 'GRPO_FAST_INIT mode=exact zero_filled=0' in capsys.readouterr().out


def test_restore_mode_zeros_only_restored_params(setup, capsys):
    abstract, mesh, sharding, reference = setup
    with B.replaced('restore', B.restored_param):
        got = values(B.create_bounded(abstract, init_fn, mesh, sharding, max_group_bytes=256))
    for k, v in reference.items():
        param = any(s in k for s in ('embedding', '/wi', '/norm')) and 'custom_linear' not in k
        if param:
            assert not got[k].any(), k
        else:   # caches, RNG state and MaxText's custom_linear exception keep their exact initial values
            np.testing.assert_array_equal(got[k], v, err_msg=k)
    assert any('cache' in k for k in reference) and any('rngs' in k for k in reference)
    assert 'GRPO_FAST_INIT mode=restore zero_filled=5' in capsys.readouterr().out


def test_rollout_mode_zeros_only_layer_params(setup):
    abstract, mesh, sharding, reference = setup
    with B.replaced('rollout_sync', B.synced_layer_param):
        got = values(B.create_bounded(abstract, init_fn, mesh, sharding, max_group_bytes=256))
    for k, v in reference.items():
        if k.startswith('layers_') and ('/wi' in k or '/norm' in k):
            assert not got[k].any(), k
        else:   # the embedding (not coverage-checked), caches and RNG state stay exact
            np.testing.assert_array_equal(got[k], v, err_msg=k)


def test_shardings_are_kept(setup):
    abstract, mesh, _, _ = setup
    _, state = nnx.split(abstract)
    sharding = jax.tree.map(lambda leaf: NamedSharding(mesh, P('fsdp') if leaf.ndim and leaf.shape[0] % 4 == 0 else P()), state)
    with B.replaced('restore', B.restored_param):
        model = B.create_bounded(abstract, init_fn, mesh, sharding)
    for (p, v), s in zip(jax.tree_util.tree_flatten_with_path(nnx.state(model))[0], jax.tree.leaves(sharding)):
        assert v.sharding == s, B._path_names(p)


def test_hooks_scope_the_fast_path():
    seen = []
    def original(config, *a, **k):
        seen.append(B._REPLACED.get() and B._REPLACED.get()[0])
    wrapped = B._wrap_from_pretrained(original)
    wrapped(types.SimpleNamespace(load_parameters_path='gs://rebecca_east5/x/model_params'))
    wrapped(types.SimpleNamespace(load_parameters_path=None))
    def load(self, rng):
        seen.append(B._REPLACED.get() and B._REPLACED.get()[0])
    lw = B._wrap_load_weights(load)
    lw(types.SimpleNamespace(vllm_config=types.SimpleNamespace(load_config=types.SimpleNamespace(load_format='dummy'))), None)
    lw(types.SimpleNamespace(vllm_config=types.SimpleNamespace(load_config=types.SimpleNamespace(load_format='auto'))), None)
    assert seen == ['restore', None, 'rollout_sync', None] and B._REPLACED.get() is None


def test_rollout_hook_requires_the_coverage_guard(monkeypatch):
    mod = types.ModuleType('maxtext.integration.vllm.maxtext_vllm_rollout')
    class Sampler:
        def update_params(self, w, f=None):
            pass
    mod.MaxTextVllmSampler = Sampler
    monkeypatch.setitem(sys.modules, 'maxtext.integration', types.ModuleType('maxtext.integration'))
    monkeypatch.setitem(sys.modules, 'maxtext.integration.vllm', types.ModuleType('maxtext.integration.vllm'))
    sys.modules['maxtext.integration.vllm'].maxtext_vllm_rollout = mod
    monkeypatch.setitem(sys.modules, 'maxtext.integration.vllm.maxtext_vllm_rollout', mod)
    with pytest.raises(RuntimeError, match='coverage guard'):
        B.install_rollout()


def test_no_reference_model_at_beta_zero(monkeypatch):
    calls = []
    def original(*a, **k):
        calls.append('original')
        return 'ref', 'ref_mesh', 'actor', 'actor_mesh', 'rollout_mesh'
    def from_pretrained(config, devices=None, wrap_with_tunix_adapter=False, tokenizer_pad_id=None):
        calls.append(('from_pretrained', wrap_with_tunix_adapter, tokenizer_pad_id))
        return 'actor', jax.sharding.Mesh(np.array(jax.devices()[:4]), ('fsdp',))
    mu = types.ModuleType('maxtext.utils.maxtext_utils')
    mu.create_device_mesh = lambda cfg, devices: np.array(jax.devices()[:4])
    monkeypatch.setitem(sys.modules, 'maxtext.utils.maxtext_utils', mu)
    monkeypatch.setattr(sys.modules['maxtext.utils'], 'maxtext_utils', mu, raising=False)
    wrapped = B._wrap_create_models(original, lambda: from_pretrained)
    sampler = types.SimpleNamespace(mesh_axes=('fsdp',))
    cfg = lambda beta, once=False: types.SimpleNamespace(rl=types.SimpleNamespace(grpo_beta=beta), load_checkpoint_only_once=once)
    assert wrapped(cfg(0.04), sampler, [], [], tokenizer_pad_id=0)[0] == 'ref'             # KL on: unchanged
    assert wrapped(cfg(0.0, once=True), sampler, [], [], tokenizer_pad_id=0)[0] == 'ref'   # MaxText's clone path: unchanged
    ref, ref_mesh, actor, actor_mesh, rollout = wrapped(cfg(0.0), sampler, [], [], tokenizer_pad_id=7)
    assert ref is None and actor == 'actor' and ref_mesh is actor_mesh and rollout.axis_names == ('fsdp',)
    assert calls == ['original', 'original', ('from_pretrained', True, 7)]


def _guarded_rollout_module(monkeypatch):
    mod = types.ModuleType('maxtext.integration.vllm.maxtext_vllm_rollout')
    def wrap_update(original, parent_update, unroll, validate):
        @__import__('functools').wraps(original)
        def update(self, w, f=None):
            return validate(w, None)
        return update
    class Sampler:
        def update_params(self, w, f=None):
            pass
    Sampler.update_params = wrap_update(Sampler.update_params, None, None, lambda w, t: 1)
    mod.MaxTextVllmSampler = Sampler
    for name in ('maxtext.integration', 'maxtext.integration.vllm'):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules['maxtext.integration.vllm'].maxtext_vllm_rollout = mod
    monkeypatch.setitem(sys.modules, 'maxtext.integration.vllm.maxtext_vllm_rollout', mod)


def _adapter_module(monkeypatch, name):
    mod = types.ModuleType(name)
    class MaxTextForCausalLM:
        def load_weights(self, rng_key):
            return B._REPLACED.get() and B._REPLACED.get()[0]
    mod.MaxTextForCausalLM = MaxTextForCausalLM
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


def test_rollout_hook_patches_the_vllm_plugin_class(monkeypatch, capsys):
    """2026-10-22 14:12: vLLM instantiates maxtext_vllm_adapter.adapter (the installed plugin), not the namespace copy."""
    _guarded_rollout_module(monkeypatch)
    monkeypatch.setitem(sys.modules, 'maxtext_vllm_adapter', types.ModuleType('maxtext_vllm_adapter'))
    plugin = _adapter_module(monkeypatch, 'maxtext_vllm_adapter.adapter')
    monkeypatch.setitem(sys.modules, 'maxtext.integration.vllm.maxtext_vllm_adapter', types.ModuleType('x'))
    namespace = _adapter_module(monkeypatch, 'maxtext.integration.vllm.maxtext_vllm_adapter.adapter')
    B.install_rollout()
    B.install_rollout()   # idempotent: no double wrapping
    dummy = types.SimpleNamespace(vllm_config=types.SimpleNamespace(load_config=types.SimpleNamespace(load_format='dummy')))
    assert plugin.MaxTextForCausalLM.load_weights(dummy, None) == 'rollout_sync'
    assert namespace.MaxTextForCausalLM.load_weights(dummy, None) == 'rollout_sync'
    assert plugin.MaxTextForCausalLM.load_weights.__wrapped__.__name__ == 'load_weights'
    assert not hasattr(plugin.MaxTextForCausalLM.load_weights.__wrapped__, '_gemma_fast_init')
    assert 'GRPO_FAST_INIT_ROLLOUT_HOOK maxtext_vllm_adapter.adapter,maxtext.integration.vllm.maxtext_vllm_adapter.adapter' in capsys.readouterr().out


def test_rollout_hook_refuses_without_the_plugin(monkeypatch):
    _guarded_rollout_module(monkeypatch)
    monkeypatch.setitem(sys.modules, 'maxtext_vllm_adapter.adapter', None)   # import fails
    monkeypatch.setitem(sys.modules, 'maxtext.integration.vllm.maxtext_vllm_adapter', types.ModuleType('x'))
    _adapter_module(monkeypatch, 'maxtext.integration.vllm.maxtext_vllm_adapter.adapter')
    with pytest.raises(RuntimeError, match='plugin package maxtext_vllm_adapter'):
        B.install_rollout()
