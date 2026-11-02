"""Bound peak initialization temporaries without changing initial values or sharding.

Fast cold start (2026-10-22, user: "yes, pursue the cold-start cut"): an exact per-group initializer re-traces and
compiles the full 26B initializer once per ~1 GiB group (121 groups each for actor and reference, 62 for the vLLM
model: ~58 of the ~65 min from launch to the first step on a v6e-32). Most of those values are discarded right away:
- trainer models with load_parameters_path: MaxText's from_pretrained deletes every weight-like leaf right after
  creation and restores it from the checkpoint (a leaf not restored stays deleted and fails loudly on use);
- the vLLM model under load_format=dummy: every transformer-layer Param is replaced by the first actor->rollout sync,
  whose coverage check (validate_direct_sync_layer_coverage) raises before any rollout if a layer Param is missing.
Only in those two contexts, and only for nnx.Param leaves of that replaced set, this fills zeros instead of computing
random values. Every other leaf (RNG state, caches, non-layer rollout params such as embeddings, anything outside the
two contexts) still comes from the unchanged exact path: the full initializer traced with the same RNG sequence.
"""
import contextlib
import contextvars
import functools
import re
import time

# None: exact initialization of every leaf. Otherwise (mode, predicate(path, variable) -> leaf is replaced later).
_REPLACED = contextvars.ContextVar('gemma_bounded_init_replaced', default=None)
_LAYER = re.compile(r'layers_\d+')


def _path_names(path):
    out = []
    for part in path:
        for attr in ('key', 'name', 'idx'):
            if hasattr(part, attr):
                out.append(str(getattr(part, attr)))
                break
        else:
            out.append(str(part))
    return out


def restored_param(path, variable):
    """Trainer models with load_parameters_path: Params MaxText deletes and restores (its custom_linear exception kept)."""
    from flax import nnx
    return isinstance(variable, nnx.Param) and not any('custom_linear' in name for name in _path_names(path))


def synced_layer_param(path, variable):
    """vLLM dummy-loaded model: transformer-layer Params, exactly the set the direct-sync coverage check enforces."""
    from flax import nnx
    return isinstance(variable, nnx.Param) and any(_LAYER.fullmatch(name) for name in _path_names(path))


@contextlib.contextmanager
def replaced(mode, predicate):
    token = _REPLACED.set((mode, predicate))
    try:
        yield
    finally:
        _REPLACED.reset(token)


def _leaf_plan(abstract_state, leaves):
    """Per leaf (in jax.tree.flatten order): (path, variable) of the nnx.Variable that holds it."""
    import jax
    from flax import nnx
    plan = []
    for path, variable in jax.tree_util.tree_flatten_with_path(abstract_state, is_leaf=lambda x: isinstance(x, nnx.Variable))[0]:
        plan += [(path, variable)] * len(jax.tree.leaves(variable))
    assert len(plan) == len(leaves), (len(plan), len(leaves))
    return plan


def create_bounded(abstract_model, init_fn, mesh=None, named_sharding=None, *, max_group_bytes=1024**3):
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from maxtext.utils import maxtext_utils_nnx
    started = time.time()
    graphdef, abstract_state = nnx.split(abstract_model)
    if named_sharding is None:
        named_sharding = maxtext_utils_nnx.nnx_extract_named_sharding(abstract_state)
    if mesh is None:
        mesh = abstract_model.mesh
    leaves, tree = jax.tree.flatten(abstract_state)
    shardings, shard_tree = jax.tree.flatten(named_sharding)
    assert tree == shard_tree
    context = _REPLACED.get()
    mode = context[0] if context else 'exact'
    if context:
        replaced_leaf = [context[1](path, variable) for path, variable in _leaf_plan(abstract_state, leaves)]
    else:
        replaced_leaf = [False] * len(leaves)
    groups, group, size = [], [], 0
    for i, leaf in enumerate(leaves):
        if replaced_leaf[i]:
            continue
        n = leaf.size * leaf.dtype.itemsize
        if group and size + n > max_group_bytes:
            groups.append(tuple(group)); group, size = [], 0
        group.append(i); size += n
    if group:
        groups.append(tuple(group))
    result = [None] * len(leaves)
    zero_bytes = 0
    with jax.set_mesh(mesh):
        zeros = {}
        for i, leaf in enumerate(leaves):
            if not replaced_leaf[i]:
                continue
            key = (tuple(leaf.shape), jnp.dtype(leaf.dtype), shardings[i])
            if key not in zeros:
                zeros[key] = jax.jit(functools.partial(jnp.zeros, key[0], key[1]), out_shardings=key[2])
            result[i] = zeros[key]()
            zero_bytes += leaf.size * leaf.dtype.itemsize
        for compiled in zeros.values():
            compiled.clear_cache()
        for number, indices in enumerate(groups):
            # Re-trace the SAME full initializer and RNG sequence. Returning only
            # this group lets XLA eliminate other allocations; no RNG is reseeded.
            def selected():
                state = nnx.state(init_fn())
                flat, actual_tree = jax.tree.flatten(state)
                assert actual_tree == tree
                return tuple(flat[i] for i in indices)
            compiled = jax.jit(selected, out_shardings=tuple(shardings[i] for i in indices))
            values = compiled()
            jax.block_until_ready(values)
            for i, value in zip(indices, values, strict=True):
                result[i] = value
            compiled.clear_cache()
            print(f'GRPO_BOUNDED_INIT group={number+1}/{len(groups)} leaves={len(indices)}', flush=True)
        jax.block_until_ready([r for r in result if r is not None])
    assert all(r is not None for r in result)
    print(f'GRPO_FAST_INIT mode={mode} zero_filled={sum(replaced_leaf)} zero_gib={zero_bytes / 2**30:.2f} '
          f'exact={len(leaves) - sum(replaced_leaf)} groups={len(groups)} seconds={time.time() - started:.1f} at={time.time():.0f}',
          flush=True)
    return nnx.merge(graphdef, jax.tree.unflatten(tree, result))


def _wrap_from_pretrained(original):
    @functools.wraps(original)
    def from_pretrained(config, *args, **kwargs):
        if config.load_parameters_path:   # MaxText deletes and restores every weight-like leaf below
            with replaced('restore', restored_param):
                return original(config, *args, **kwargs)
        return original(config, *args, **kwargs)
    return from_pretrained


def _wrap_load_weights(original):
    @functools.wraps(original)
    def load_weights(self, rng_key):
        if self.vllm_config.load_config.load_format == 'dummy':   # replaced by the coverage-checked first sync
            with replaced('rollout_sync', synced_layer_param):
                return original(self, rng_key)
        return original(self, rng_key)
    load_weights._gemma_fast_init = True
    return load_weights


def install(fast=True):
    from maxtext.utils import maxtext_utils_nnx
    maxtext_utils_nnx.create_nnx_sharded_model = create_bounded
    if fast:
        from maxtext.utils import model_creation_utils
        model_creation_utils.from_pretrained = _wrap_from_pretrained(model_creation_utils.from_pretrained)


def install_rollout():
    """After gemma_direct_sync_guard.install(): the rollout fast path relies on its coverage check, which raises at the
    first actor->rollout sync (before any rollout) when a transformer-layer Param is not covered."""
    from maxtext.integration.vllm import maxtext_vllm_rollout
    update = maxtext_vllm_rollout.MaxTextVllmSampler.update_params
    if getattr(update, '__wrapped__', None) is None or 'validate' not in update.__code__.co_freevars:
        raise RuntimeError('rollout fast init needs the direct-sync coverage guard installed first')
    # vLLM instantiates the class from the separately installed top-level plugin package maxtext_vllm_adapter
    # (src/maxtext/integration/vllm/setup.py, entry point maxtext_vllm_adapter:register): a different class object from
    # maxtext.integration.vllm.maxtext_vllm_adapter.adapter. Patching only the latter left the 2026-10-22 14:12 attempts
    # on the exact path. Patch every importable copy; the plugin copy is required.
    import importlib
    patched = []
    for name in ('maxtext_vllm_adapter.adapter', 'maxtext.integration.vllm.maxtext_vllm_adapter.adapter'):
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        cls = module.MaxTextForCausalLM
        if not getattr(cls.load_weights, '_gemma_fast_init', False):
            cls.load_weights = _wrap_load_weights(cls.load_weights)
        patched.append(name)
    if 'maxtext_vllm_adapter.adapter' not in patched:
        raise RuntimeError('vLLM plugin package maxtext_vllm_adapter not importable; rollout fast init would not engage')
    print('GRPO_FAST_INIT_ROLLOUT_HOOK ' + ','.join(patched), flush=True)


def _wrap_create_models(original, from_pretrained_attr):
    @functools.wraps(original)
    def create_models_and_meshes(trainer_config, sampler_config, trainer_devices, sampler_devices, tokenizer_pad_id=None):
        # rl.grpo_beta is the coefficient train_rl hands GRPO (train_rl.py:560/590) and validate_config pins to 0.0; the
        # top-level grpo_beta (0.08 in the resolved config) is not used on this path: do not switch to it.
        if float(trainer_config.rl.grpo_beta) != 0.0 or trainer_config.load_checkpoint_only_once:
            return original(trainer_config, sampler_config, trainer_devices, sampler_devices, tokenizer_pad_id=tokenizer_pad_id)
        from jax.sharding import Mesh
        from maxtext.utils import maxtext_utils
        actor_model, actor_mesh = from_pretrained_attr()(trainer_config, devices=trainer_devices, wrap_with_tunix_adapter=True,
                                                         tokenizer_pad_id=tokenizer_pad_id)
        rollout_mesh = Mesh(maxtext_utils.create_device_mesh(sampler_config, sampler_devices), sampler_config.mesh_axes)
        print('GRPO_NO_REFERENCE_MODEL grpo_beta=0.0: tunix computes reference log-probs only when beta != 0; '
              'the actor mesh stands in for the REFERENCE role mesh', flush=True)
        return None, actor_mesh, actor_model, actor_mesh, rollout_mesh
    return create_models_and_meshes


def install_no_reference():
    """beta = 0 (the entry's validate_config enforces it): tunix's GRPOLearner computes reference log-probs only when
    beta != 0 (ref_per_token_logps=None otherwise) and RLCluster accepts reference=None, so the reference model MaxText's
    create_models_and_meshes builds unconditionally is never used. Skip it (plan: reference_model none): ~1 GiB-group
    init + checkpoint load and 3.2 GiB/chip of pinned host memory (it never occupied HBM during updates)."""
    from maxtext.utils import model_creation_utils
    model_creation_utils.create_models_and_meshes = _wrap_create_models(
        model_creation_utils.create_models_and_meshes, lambda: model_creation_utils.from_pretrained)
