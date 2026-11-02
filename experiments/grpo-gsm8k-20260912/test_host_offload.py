"""Execute the pinned trainer's actual numerical core on eight CPU devices.

Extract only the numerical methods to avoid installing TPU serving, cloud
logging, and dataset dependencies on the controller. This is not a TPU smoke.
"""
import ast
import contextlib
import dataclasses
import functools
import os
from pathlib import Path
import sys
import tempfile
import types
from unittest import mock

import flax
from flax import nnx
import jax
from jax.interpreters import pxla
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import host_offload
import memory_diagnostic
import runtime_patch

ROOT = Path(__file__).parent
UPSTREAM = ROOT / 'host-offload-validation/upstream/tunix/sft'


def numerical_module(source, utils):
    tree = ast.parse(source)
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in {'TrainingConfig', 'GradientAccumulator'}:
            nodes.append(node)
        elif isinstance(node, ast.ClassDef) and node.name == 'PeftTrainer':
            wanted = {'__init__', '_train_step', '_eval_step', 'create_train_step_fn',
                      'create_eval_step_fn', 'jit_train_and_eval_step', '_shard_optimizer'}
            node.body = [x for x in node.body if isinstance(x, ast.FunctionDef) and x.name in wanted]
            init = next(x for x in node.body if x.name == '__init__')
            # Use the unmodified constructor through optimizer + accumulator
            # initialization. External checkpoint/logger setup is outside this test.
            cut = next(i for i, x in enumerate(init.body) if isinstance(x, ast.Assign)
                       and any(isinstance(t, ast.Attribute) and t.attr == 'loss_fn' for t in x.targets))
            init.body = init.body[:cut]
            node.bases = []
            nodes.append(node)
    mod = types.ModuleType('pinned_numerical_core_' + str(id(source)))
    sys.modules[mod.__name__] = mod
    mod.__dict__.update(dict(nnx=nnx, jax=jax, jnp=jnp, np=np, optax=optax,
                            dataclasses=dataclasses, functools=functools,
                            pxla=pxla, shd=jax.sharding, utils=utils,
                            host_offload=host_offload, memory_diagnostic=memory_diagnostic))
    code = 'from __future__ import annotations\n' + ast.unparse(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(code, str(UPSTREAM/'peft_trainer.py'), 'exec'), mod.__dict__)
    return mod


@pytest.fixture(scope='module')
def cores():
    utils = types.ModuleType('tunix.sft.utils')
    sys.modules[utils.__name__] = utils
    utils.__dict__.update(flax=flax, jax=jax, jnp=jnp)
    tree = ast.parse((UPSTREAM/'utils.py').read_text())
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name in {'WeightedMetric', 'LossOutput'}]
    exec('from __future__ import annotations\n' + ast.unparse(ast.Module(body=classes, type_ignores=[])), utils.__dict__)
    utils.is_lora_enabled = lambda model: False
    source = (UPSTREAM/'peft_trainer.py').read_text()
    original = numerical_module(source, utils)
    with tempfile.TemporaryDirectory() as temp:
        venv = Path(temp)
        package = venv/'lib/python3.12/site-packages/tunix'
        target = package/'sft/peft_trainer.py'
        target.parent.mkdir(parents=True)
        # Apply the same ownership wrapper anchor as the existing deployed patch.
        staged = source.replace('from flax import nnx', 'from flax import nnx\nfrom tunix import memory_diagnostic')
        anchor = '    self.optimizer = nnx.Optimizer(self.model, optimizer, wrt=wrt_target)'
        staged = staged.replace(anchor, '    if memory_diagnostic.enabled():\n      optimizer = memory_diagnostic.sharded_optimizer(optimizer)\n' + anchor)
        target.write_text(staged)
        runtime_patch.patch_host_optimizer(venv)
        patched = target.read_text()
        runtime_patch.patch_host_optimizer(venv)
        assert target.read_text() == patched
        compile(patched, str(target), 'exec')
        modified = numerical_module(patched, utils)
    tunix = types.ModuleType('tunix')
    sft = types.ModuleType('tunix.sft')
    sft.peft_trainer = modified
    sft.utils = utils
    tunix.sft = sft
    with mock.patch.dict(sys.modules, {'tunix': tunix, 'tunix.sft': sft,
                                      'tunix.sft.peft_trainer': modified, 'tunix.sft.utils': utils}):
        yield original, modified, utils


def tx():
    def factory(learning_rate):
        return optax.chain(optax.clip_by_global_norm(0.1),
                           optax.adamw(learning_rate, b1=.9, b2=.99, weight_decay=.03))
    return optax.inject_hyperparams(factory)(learning_rate=optax.linear_schedule(.01, .002, 5))


def make_trainer(core, host, depth, dtype, weighted, utils, device_order=None):
    devices=np.array(jax.devices("cpu"))
    if device_order is not None: devices=devices[device_order]
    mesh = jax.sharding.Mesh(devices.reshape(4, 2), ("fsdp", "tp"))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('fsdp', 'tp'))
    weight = jax.device_put(np.linspace(-.5, .5, 128).reshape(16, 8).astype(np.float32), sharding).astype(dtype)
    model = nnx.Dict(weight=nnx.Param(weight), bias=nnx.Param(jax.device_put(jnp.ones((16, 8), dtype), sharding)))
    cfg = core.TrainingConfig(eval_every_n_steps=0, gradient_accumulation_steps=depth)
    with mock.patch.dict(os.environ, GEMMA_GRPO_HOST_OPTIMIZER='1' if host else '0', GEMMA_GRPO_MEMORY_FIXES='0'):
        trainer = core.PeftTrainer(model, tx(), cfg)
    def loss_fn(model, x, y, mask):
        residual = model.weight[...] * x + model.bias[...] - y
        summed = jnp.sum((residual.astype(jnp.float32)**2) * mask)
        if weighted:
            return utils.LossOutput(utils.WeightedMetric(summed, jnp.sum(mask)), {'mse': utils.WeightedMetric(summed, jnp.sum(mask))})
        return summed / jnp.sum(mask)
    trainer.loss_fn = loss_fn
    trainer.eval_loss_fn = loss_fn
    trainer.gen_model_input_fn = lambda x: x
    trainer._has_aux = False
    trainer._jitted_train_step_fn = trainer._jitted_eval_step_fn = None
    return trainer, sharding


def compare(a, b, dtype):
    aa, ta = jax.tree.flatten(a)
    bb, tb = jax.tree.flatten(b)
    assert ta == tb
    for x, y in zip(aa, bb):
        assert x.dtype == y.dtype
        np.testing.assert_allclose(np.asarray(x).astype(float), np.asarray(y).astype(float),
                                   rtol=.02 if dtype == jnp.bfloat16 else 2e-5,
                                   atol=.008 if dtype == jnp.bfloat16 else 2e-6)


@pytest.mark.parametrize('depth,weighted,dtype', [(1,False,jnp.float32),(1,True,jnp.float32),(1,False,jnp.bfloat16),(1,True,jnp.bfloat16),
    (3,False,jnp.float32),(3,True,jnp.float32),(3,False,jnp.bfloat16),(3,True,jnp.bfloat16)])
def test_split_matches_original(cores, depth, weighted, dtype):
    original, modified, utils = cores
    ref, sharding = make_trainer(original, False, depth, dtype, weighted, utils)
    got, _ = make_trainer(modified, True, depth, dtype, weighted, utils)
    original_step = nnx.jit(ref._train_step)
    with mock.patch.dict(os.environ, GEMMA_GRPO_HOST_OPTIMIZER='1'):
        host_step, _ = got.jit_train_and_eval_step(cache_nnx_graph=True)
    # Exercise the exact pinned trainer loop introspection that failed on TPU.
    assert isinstance(host_step.func.jitted_fn._cache_size(), int)
    assert got.optimizer.step[...] == 0
    # Multiple optimizer steps exercise Adam moments and the LR schedule.
    for i in range(depth * 3):
        mask = np.ones((16, 8), np.float32)
        mask[:i % 4] = 0  # unequal true denominators across microbatches
        inputs = {k: jax.device_put(v, sharding) for k, v in dict(
            x=np.full((16,8), 1+i*.13, np.float32),
            y=np.full((16,8), -.3+i*.07, np.float32), mask=mask).items()}
        update = (i+1) % depth == 0
        want = original_step(ref.model, ref.optimizer, ref.grad_accumulator, inputs, jnp.asarray(update))
        actual = host_step(inputs, is_update_step=jnp.asarray(update))
        compare(want, actual, dtype)
        compare(nnx.state(ref.model), nnx.state(got.model), dtype)
        compare(nnx.state(ref.optimizer), nnx.state(got.optimizer), dtype)
        compare(nnx.state(ref.grad_accumulator), nnx.state(got.grad_accumulator), dtype)
        assert int(got.optimizer.step[...]) == (i+1)//depth
        host_offload.assert_cpu(nnx.state(got.optimizer))
        for x in jax.tree.leaves(nnx.state(got.optimizer)):
            assert x.sharding == host_offload.cpu_sharding()
        for x in jax.tree.leaves(nnx.state(got.grad_accumulator)):
            assert x.sharding == host_offload.cpu_sharding()
        assert got.model.weight[...].sharding == sharding


def test_ram_and_multi_host_fail_closed():
    with mock.patch.object(jax, 'process_count', return_value=2):
        with pytest.raises(RuntimeError, match='single-host'):
            host_offload.cpu_sharding()
    with mock.patch.object(Path, 'read_text', return_value='MemAvailable: 1 kB\n'):
        with pytest.raises(RuntimeError, match='RAM gate'):
            host_offload.host_optimizer(tx()).init({'w': jnp.ones((64, 64))})


def test_adam_initializer_is_shape_only():
    optimizer = tx()
    zeros = {'w': jnp.zeros((4, 4), jnp.bfloat16)}
    ones = {'w': jnp.ones((4, 4), jnp.bfloat16)}
    compare(optimizer.init(zeros), optimizer.init(ones), jnp.bfloat16)
    compare(optimizer.init(ones), host_offload.host_optimizer(optimizer).init(ones), jnp.bfloat16)


def test_orbax_optimizer_resume(cores, tmp_path):
    import orbax.checkpoint as ocp
    _, modified, utils = cores
    uninterrupted, sharding = make_trainer(modified, True, 2, jnp.float32, True, utils)
    with mock.patch.dict(os.environ, GEMMA_GRPO_HOST_OPTIMIZER='1'):
        step, _ = uninterrupted.jit_train_and_eval_step()
    inputs = {k: jax.device_put(np.full((16,8), v, np.float32), sharding)
              for k, v in dict(x=.7, y=-.5, mask=1.).items()}
    step(inputs, is_update_step=jnp.asarray(False))
    step(inputs, is_update_step=jnp.asarray(True))
    state = {name: nnx.to_pure_dict(nnx.state(getattr(uninterrupted, name)))
             for name in ('model', 'optimizer')}
    with ocp.StandardCheckpointer() as checkpointer:
        checkpointer.save(tmp_path/'checkpoint', state)
        checkpointer.wait_until_finished()
        restored = checkpointer.restore(tmp_path/'checkpoint', state)
    resumed, _ = make_trainer(modified, True, 2, jnp.float32, True, utils)
    for name in ('model', 'optimizer'):
        target = nnx.state(getattr(resumed, name))
        nnx.replace_by_pure_dict(target, restored[name])
        nnx.update(getattr(resumed, name), target)
    with mock.patch.dict(os.environ, GEMMA_GRPO_HOST_OPTIMIZER='1'):
        resumed_step, _ = resumed.jit_train_and_eval_step()
    for update in [False, True]:
        step(inputs, is_update_step=jnp.asarray(update))
        resumed_step(inputs, is_update_step=jnp.asarray(update))
    assert int(resumed.optimizer.step[...]) == 2
    compare(nnx.state(uninterrupted.model), nnx.state(resumed.model), jnp.float32)
    compare(nnx.state(uninterrupted.optimizer), nnx.state(resumed.optimizer), jnp.float32)


def test_tuple_auxiliary_loss(cores):
    original, modified, utils = cores
    ref, sharding = make_trainer(original, False, 2, jnp.float32, False, utils)
    got, _ = make_trainer(modified, True, 2, jnp.float32, False, utils)
    for trainer in (ref, got):
        fn = trainer.loss_fn
        @functools.wraps(fn)
        def with_aux(model, *args, _fn=fn, **kwargs):
            loss = _fn(model, *args, **kwargs)
            return loss, {'diagnostic': loss * 2}
        trainer.loss_fn = with_aux
        trainer._has_aux = True
    # The upstream numerical method's cast/typing imports are used in this branch.
    from typing import cast, Tuple
    ref._train_step.__func__.__globals__.update(cast=cast, Tuple=Tuple, Any=object)
    ref_step = nnx.jit(ref._train_step)
    with mock.patch.dict(os.environ, GEMMA_GRPO_HOST_OPTIMIZER='1'):
        step, _ = got.jit_train_and_eval_step()
    inputs = {k: jax.device_put(np.full((16,8), v, np.float32), sharding)
              for k, v in dict(x=.7, y=-.5, mask=1.).items()}
    for update in [False, True]:
        want = ref_step(ref.model, ref.optimizer, ref.grad_accumulator, inputs, jnp.asarray(update))
        actual = step(inputs, is_update_step=jnp.asarray(update))
        compare(want, actual, jnp.float32)
    compare(nnx.state(ref.optimizer), nnx.state(got.optimizer), jnp.float32)


def test_patch_rejects_changed_loss_semantics(tmp_path):
    target = tmp_path/'lib/python3.12/site-packages/tunix/sft/peft_trainer.py'
    target.parent.mkdir(parents=True)
    source = (UPSTREAM/'peft_trainer.py').read_text().replace(
        'return out.primary_loss.unreduced_sum, out', 'return out.primary_loss.compute(), out')
    target.write_text(source)
    with pytest.raises(RuntimeError, match='numerical semantics changed'):
        runtime_patch.patch_host_optimizer(tmp_path)
    assert target.read_text() == source


def test_combined_runtime_patch_idempotence(tmp_path):
    package = tmp_path/'lib/python3.12/site-packages'
    for relative in ('tunix/sft/peft_trainer.py', 'tunix/rl/rl_cluster.py'):
        target = package/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT/'host-offload-validation/upstream'/relative).read_bytes())
    runtime_patch.patch_memory_ownership(tmp_path)
    runtime_patch.patch_host_optimizer(tmp_path)
    target = package/'tunix/sft/peft_trainer.py'
    first = target.read_text()
    runtime_patch.patch_memory_ownership(tmp_path)
    runtime_patch.patch_host_optimizer(tmp_path)
    assert target.read_text() == first
    compile(first, str(target), 'exec')


def test_disabled_keeps_original_path(cores):
    original, modified, utils = cores
    ref, sharding = make_trainer(original, False, 1, jnp.float32, False, utils)
    got, _ = make_trainer(modified, False, 1, jnp.float32, False, utils)
    with mock.patch.dict(os.environ, GEMMA_GRPO_HOST_OPTIMIZER='0'):
        ref_step, _ = ref.jit_train_and_eval_step()
        got_step, _ = got.jit_train_and_eval_step()
    inputs = {k: jax.device_put(np.full((16,8), v, np.float32), sharding)
              for k, v in dict(x=.7, y=-.5, mask=1.).items()}
    compare(ref_step(inputs, is_update_step=jnp.asarray(True)),
            got_step(inputs, is_update_step=jnp.asarray(True)), jnp.float32)
    compare(nnx.state(ref.model), nnx.state(got.model), jnp.float32)
    compare(nnx.state(ref.optimizer), nnx.state(got.optimizer), jnp.float32)


def test_cpu_update_reuses_donated_buffers(cores):
    import inspect
    _, modified, utils = cores
    trainer, _ = make_trainer(modified, True, 3, jnp.bfloat16, True, utils)
    with mock.patch.dict(os.environ, GEMMA_GRPO_HOST_OPTIMIZER='1'):
        step, _ = trainer.jit_train_and_eval_step()
    functions = inspect.getclosurevars(step.func).nonlocals
    graph, state = nnx.split(trainer.model)
    model = nnx.merge(graph, host_offload.to_cpu(state))
    update = functions['apply_accumulated']
    memory = update.lower(model, trainer.optimizer, trainer.grad_accumulator).compile().memory_analysis()
    # All large persistent outputs (params, moments, accumulator) reuse inputs.
    # Scalar counters/metrics are immaterial to the full model RAM estimate.
    arrays = jax.tree.leaves(nnx.state(model)) + jax.tree.leaves(nnx.state(trainer.optimizer)) + jax.tree.leaves(nnx.state(trainer.grad_accumulator))
    persistent = sum(x.size*x.dtype.itemsize for x in arrays if x.size > 1)
    assert memory.alias_size_in_bytes >= persistent, memory
    grads = host_offload.to_cpu(nnx.state(model, nnx.Param))
    accumulation = functions['accumulate'].lower(trainer.grad_accumulator, grads, jnp.asarray(1.,jnp.float32)).compile().memory_analysis()
    accumulator_bytes = sum(x.size*x.dtype.itemsize for x in jax.tree.leaves(nnx.state(trainer.grad_accumulator)) if x.size > 1)
    assert accumulation.alias_size_in_bytes >= accumulator_bytes, accumulation
    print('CPU_UPDATE_MEMORY', memory, 'ACCUMULATE_MEMORY', accumulation)


def test_host_update_preserves_reordered_actor_mesh_and_alias(cores):
    original, modified, utils=cores
    ref,_=make_trainer(original,False,3,jnp.float32,True,utils)
    got,sharding=make_trainer(modified,True,3,jnp.float32,True,utils,[0,1,2,3,7,6,5,4])
    alias=got.model
    native=nnx.jit(ref._train_step)
    with mock.patch.dict(os.environ,GEMMA_GRPO_HOST_OPTIMIZER='1'):
        step,_=got.jit_train_and_eval_step()
    for i in range(6):
        x=np.arange(128,dtype=np.float32).reshape(16,8)/128+i*.03
        mask=np.ones_like(x);mask[:i%4]=0
        inputs=dict(x=x,y=-x,mask=mask)
        want=native(ref.model,ref.optimizer,ref.grad_accumulator,inputs,jnp.asarray(i%3==2))
        actual=step(inputs,is_update_step=jnp.asarray(i%3==2))
        compare(want,actual,jnp.float32)
        compare(nnx.state(ref.model),nnx.state(got.model),jnp.float32)
        compare(nnx.state(ref.optimizer),nnx.state(got.optimizer),jnp.float32)
        assert got.model is alias and got.model.weight[...].sharding==sharding
    assert int(got.optimizer.step[...])==2
