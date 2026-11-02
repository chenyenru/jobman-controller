"""CPU tests (real JAX 0.11.0 / Flax 0.12.8 / optax) of gemma_split_train_step.move_optimizer: the Adam state goes to
pinned host memory for the accumulation microsteps and back for the update, with bit-identical training results.

Run: XLA_FLAGS=--xla_force_host_platform_device_count=4 FAST_INIT_RUN_DIR=<run dir> <jax cpu venv>/bin/python -m pytest -q tests/test_optimizer_offload.py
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
import optax
from flax import nnx
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

sys.path.insert(0, str(RUN))
import gemma_split_train_step as S   # noqa: E402


def setup(seed=0):
    mesh = Mesh(np.array(jax.devices()[:4]), ('fsdp',))
    model = nnx.Linear(8, 16, rngs=nnx.Rngs(seed))
    shard = NamedSharding(mesh, P(None, 'fsdp'))
    nnx.update(model, jax.tree.map(lambda a: jax.device_put(a, shard if a.ndim == 2 else NamedSharding(mesh, P())), nnx.state(model)))
    opt = nnx.Optimizer(model, optax.adam(1e-2), wrt=nnx.Param)
    # As tunix's _shard_optimizer does in production: every optimizer leaf on the mesh.
    nnx.update(opt, jax.tree.map(lambda a: jax.device_put(a, shard if a.ndim == 2 else NamedSharding(mesh, P())), nnx.state(opt)))
    return model, opt


@nnx.jit
def grads_of(model, x):
    return nnx.grad(lambda m: jnp.sum(m(x) ** 2))(model)


@nnx.jit
def apply(model, opt, g):
    opt.update(model, g)


def train(offload, steps=3, micro=4):
    model, opt = setup()
    trainer = types.SimpleNamespace(optimizer=opt)
    shardings = jax.tree.map(lambda a: a.sharding, nnx.state(opt))
    xs = jax.random.normal(jax.random.key(1), (steps, micro, 2, 8))
    kinds = []
    for s in range(steps):
        if offload:
            placed = [a.sharding for a in jax.tree.leaves(nnx.state(opt))]
            S.move_optimizer(trainer, shardings, 'pinned_host')
            kinds.append({a.sharding.memory_kind for a in jax.tree.leaves(nnx.state(opt))})
        acc = None
        for m in range(micro):
            g = grads_of(model, xs[s, m])
            acc = g if acc is None else jax.tree.map(jnp.add, acc, g)
        if offload:
            S.move_optimizer(trainer, shardings, 'device')
            assert [a.sharding for a in jax.tree.leaves(nnx.state(opt))] == placed   # the round trip restores the exact placement
        apply(model, opt, acc)
    return nnx.state(model), nnx.state(opt), kinds


def test_offload_is_bit_identical_and_really_on_host():
    base_model, base_opt, _ = train(False)
    model, opt, kinds = train(True)
    assert all(k == {'pinned_host'} for k in kinds) and len(kinds) == 3
    for a, b in zip(jax.tree.leaves(base_model) + jax.tree.leaves(base_opt), jax.tree.leaves(model) + jax.tree.leaves(opt)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_move_reports_kind_and_refuses_partial_moves(monkeypatch):
    model, opt = setup()
    trainer = types.SimpleNamespace(optimizer=opt)
    shardings = jax.tree.map(lambda a: a.sharding, nnx.state(opt))
    rec = S.move_optimizer(trainer, shardings, 'pinned_host')
    assert rec['kind'] == 'pinned_host' and rec['seconds'] >= 0
    monkeypatch.setattr(S, 'nnx', types.SimpleNamespace(state=nnx.state, update=lambda *a: None))   # a move that does not stick
    with pytest.raises(RuntimeError, match='not moved to device'):
        S.move_optimizer(trainer, shardings, 'device')


def test_optimizer_left_on_host_is_recovered():
    model, opt = setup()
    trainer = types.SimpleNamespace(optimizer=opt)
    shardings = jax.tree.map(lambda a: a.sharding, nnx.state(opt))
    trainer._grpo_optimizer_shardings = shardings
    S.move_optimizer(trainer, shardings, 'pinned_host'); trainer._grpo_optimizer_on_host = True   # train() ended mid-accumulation
    S.ensure_optimizer_on_device(trainer)
    assert not trainer._grpo_optimizer_on_host
    assert {a.sharding.memory_kind for a in jax.tree.leaves(nnx.state(opt))} == {'device'}
    S.ensure_optimizer_on_device(trainer)   # idempotent


def test_offload_refuses_when_host_ram_is_short(monkeypatch, tmp_path):
    model, opt = setup()
    trainer = types.SimpleNamespace(optimizer=opt)
    shardings = jax.tree.map(lambda a: a.sharding, nnx.state(opt))
    real_read = Path.read_text
    monkeypatch.setattr(Path, 'read_text', lambda self, *a, **k: 'MemAvailable:       0 kB\n' if str(self) == '/proc/meminfo' else real_read(self, *a, **k))
    with pytest.raises(RuntimeError, match='Insufficient host RAM'):
        S.move_optimizer(trainer, shardings, 'pinned_host')
    assert {a.sharding.memory_kind for a in jax.tree.leaves(nnx.state(opt))} == {'device'}   # nothing moved
