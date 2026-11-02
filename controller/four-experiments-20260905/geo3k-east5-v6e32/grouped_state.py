"""Pure state packing for an unintegrated grouped-decode prototype.

Logical inputs retain [group, original_row] order. Packed device arrays use
[original_row, group] order, so an FSDP-sharded original row keeps its device.
This module neither samples tokens nor changes model/checkpoint/scheduler state.
"""
from __future__ import annotations

import dataclasses
import operator
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

ROW_FIELDS = ('token_buffer', 'token_valid_mask', 'next_position', 'cache',
              'done', 'logits_buffer', 'sampled_logprobs_buffer')


class SamplingStatic(NamedTuple):
    total_sampling_steps: int
    num_input_tokens: int
    sampling_mode: str
    temperature: float
    top_p: float
    top_k: int | None
    forbidden_token_ids: tuple[int, ...] | None


@jax.tree_util.register_pytree_node_class
@dataclasses.dataclass(frozen=True)
class GroupedState:
    rows: dict[str, Any]
    keys: jax.Array  # [groups,2] legacy keys, or [groups] typed keys
    group_steps: jax.Array  # Original scalar clocks, frozen for stopped groups.
    decoding_step: jax.Array  # Common clock for groups that are still active.
    static: SamplingStatic
    num_groups: int
    rows_per_group: int

    def replace(self, **updates):
        return dataclasses.replace(self, **updates)

    def tree_flatten(self):
        children = (self.rows, self.keys, self.group_steps, self.decoding_step)
        auxiliary = (self.static, self.num_groups, self.rows_per_group)
        return children, auxiliary

    @classmethod
    def tree_unflatten(cls, auxiliary, children):
        static, groups, rows = auxiliary
        return cls(*children, static, groups, rows)


def _positive_int(value, name):
    try:
        result = operator.index(value)
    except TypeError as error:
        raise ValueError(f'{name} must be a static integer') from error
    if isinstance(value, (bool, np.bool_)) or result < 1:
        raise ValueError(f'{name} must be positive')
    return result


def _array(value):
    if not hasattr(value, 'shape') or not hasattr(value, 'dtype'):
        raise ValueError('Row leaves must be arrays or None')
    if value.ndim < 1 or value.shape[0] < 1:
        raise ValueError('Row leaves need a nonempty leading row dimension')
    return value


def _named_sharding(value):
    try:
        sharding = value.sharding
    except AttributeError:
        return None
    return sharding if isinstance(sharding, jax.sharding.NamedSharding) else None


def _matching_sharding(values):
    shardings = [_named_sharding(value) for value in values]
    if any(s is not None for s in shardings):
        reference = shardings[0]
        if reference is None or any(s is None or not reference.is_equivalent_to(s, values[0].ndim)
                                    for s in shardings):
            raise ValueError('Corresponding row leaves have different NamedShardings')
        return reference
    return None


def _constrain(value, sharding):
    return (jax.lax.with_sharding_constraint(value, sharding)
            if sharding is not None else value)


def group_major_to_packed(value):
    """[groups, rows, ...] -> [rows*groups, ...], preserving within-device rows."""
    _array(value)
    if value.ndim < 2 or value.shape[1] < 1:
        raise ValueError('Group-major arrays require [groups, rows, ...]')
    order = (1, 0, *range(2, value.ndim))
    return jnp.transpose(value, order).reshape(value.shape[0] * value.shape[1], *value.shape[2:])


def packed_to_group_major(value, num_groups):
    """[rows*groups, ...] -> [groups, rows, ...] without changing logical rows."""
    _array(value)
    groups = _positive_int(num_groups, 'num_groups')
    if value.shape[0] % groups:
        raise ValueError('Packed row count is not divisible by num_groups')
    result = value.reshape(value.shape[0] // groups, groups, *value.shape[1:])
    return jnp.transpose(result, (1, 0, *range(2, result.ndim)))


def pack_rows(group_trees: Sequence[Any]):
    """Pack matching row-only pytrees; scalar clocks/keys must stay separate.

    NamedSharding is preserved per leaf, including replicated leaves. This does
    not assume any physical device ordering. None leaves must match in every
    tree. Shape/dtype checks inspect metadata only and never copy a cache to host.
    """
    if not group_trees:
        raise ValueError('At least one row tree is required')
    flattened = [jax.tree.flatten(tree, is_leaf=lambda x: x is None) for tree in group_trees]
    leaves0, structure = flattened[0]
    if any(tree != structure for _, tree in flattened):
        raise ValueError('Row pytrees have different structures')
    row_count = None
    outputs = []
    for values in zip(*(leaves for leaves, _ in flattened)):
        if values[0] is None:
            if any(value is not None for value in values):
                raise ValueError('None row leaves differ between groups')
            outputs.append(None)
            continue
        if any(value is None for value in values):
            raise ValueError('None row leaves differ between groups')
        arrays = [_array(value) for value in values]
        first = arrays[0]
        if any(value.shape != first.shape or value.dtype != first.dtype for value in arrays):
            raise ValueError('Corresponding row leaves must have equal shapes and dtypes')
        if row_count is None:
            row_count = first.shape[0]
        if first.shape[0] != row_count:
            raise ValueError('Row leaves disagree on the leading row count')
        sharding = _matching_sharding(arrays)
        # Stack within each existing row; flatten only the row/group pair.
        stacked = jnp.stack(arrays, axis=1)
        packed = stacked.reshape(row_count * len(arrays), *first.shape[1:])
        outputs.append(_constrain(packed, sharding))
    if row_count is None:
        raise ValueError('Row tree contains no arrays')
    return jax.tree.unflatten(structure, outputs)


def unpack_rows(packed_tree, num_groups):
    """Inverse of pack_rows, returning trees in their original group order."""
    groups = _positive_int(num_groups, 'num_groups')
    leaves, structure = jax.tree.flatten(packed_tree, is_leaf=lambda x: x is None)
    results = [[] for _ in range(groups)]
    row_count = None
    for value in leaves:
        if value is None:
            for result in results:
                result.append(None)
            continue
        _array(value)
        if row_count is None:
            row_count = value.shape[0]
        if value.shape[0] != row_count:
            raise ValueError('Packed row leaves disagree on their row count')
        restored = packed_to_group_major(value, groups)
        sharding = _named_sharding(value)
        for group, result in enumerate(results):
            result.append(_constrain(restored[group], sharding))
    if row_count is None:
        raise ValueError('Packed tree contains no arrays')
    return tuple(jax.tree.unflatten(structure, result) for result in results)


def active_groups(done, num_groups):
    """A group stays active until ALL its original rows have stopped."""
    if done.ndim != 1 or done.dtype != jnp.bool_:
        raise ValueError('done must be a boolean row vector')
    return jnp.any(~packed_to_group_major(done, num_groups), axis=1)


def select_group_values(active, proposed, previous):
    """Freeze group-key/counter values; unlike row selection, axis0 is groups."""
    if active.ndim != 1 or active.dtype != jnp.bool_:
        raise ValueError('active must be a boolean group vector')
    if proposed.shape != previous.shape or proposed.dtype != previous.dtype:
        raise ValueError('Proposed/previous group values differ in shape or dtype')
    if proposed.ndim < 1 or proposed.shape[0] != active.shape[0]:
        raise ValueError('Group values do not match active group count')
    mask = active.reshape(active.shape[0], *(1 for _ in proposed.shape[1:]))
    return jnp.where(mask, proposed, previous)


def select_active_rows(active, proposed_tree, previous_tree):
    """Freeze whole inactive groups, not individual rows that already hit EOS."""
    if active.ndim != 1 or active.dtype != jnp.bool_ or active.shape[0] < 1:
        raise ValueError('active must be a nonempty boolean group vector')
    new_leaves, structure = jax.tree.flatten(proposed_tree, is_leaf=lambda x: x is None)
    old_leaves, old_structure = jax.tree.flatten(previous_tree, is_leaf=lambda x: x is None)
    if structure != old_structure:
        raise ValueError('Proposed/previous row pytrees have different structures')
    result = []
    row_count = None
    for proposed, previous in zip(new_leaves, old_leaves):
        if proposed is None and previous is None:
            result.append(None)
            continue
        if proposed is None or previous is None:
            raise ValueError('Proposed/previous None row leaves differ')
        _array(proposed)
        _array(previous)
        if proposed.shape != previous.shape or proposed.dtype != previous.dtype:
            raise ValueError('Proposed/previous row leaves differ in shape or dtype')
        if row_count is None:
            row_count = proposed.shape[0]
        if proposed.shape[0] != row_count or row_count % active.shape[0]:
            raise ValueError('Packed row count does not match group selection')
        mask = jnp.tile(active, row_count // active.shape[0])
        mask = mask.reshape(row_count, *(1 for _ in proposed.shape[1:]))
        sharding = _matching_sharding((proposed, previous))
        result.append(_constrain(jnp.where(mask, proposed, previous), sharding))
    if row_count is None:
        raise ValueError('Row selection has no arrays')
    return jax.tree.unflatten(structure, result)


def _get(state, name):
    try:
        return state[name] if isinstance(state, Mapping) else getattr(state, name)
    except (KeyError, AttributeError) as error:
        raise ValueError('Sampling state is missing field ' + name) from error


def _scalar_step(value, total_steps):
    if value.shape != () or not np.issubdtype(value.dtype, np.integer):
        raise ValueError('decoding_step must be an integer scalar')
    if isinstance(value, jax.core.Tracer):
        raise ValueError('pack_sampling_states validates scalar clocks at a host boundary')
    step = int(np.asarray(value))  # One scalar only; never a KV/token buffer.
    if step < 0 or step >= total_steps:
        raise ValueError('decoding_step is outside the token buffer')
    return step


def _validate_rows(rows, static):
    tokens = rows['token_buffer']
    if tokens.ndim != 2 or not np.issubdtype(tokens.dtype, np.integer):
        raise ValueError('token_buffer must be an integer [rows,steps] array')
    batch, width = tokens.shape
    if batch < 1 or width != static.total_sampling_steps:
        raise ValueError('token_buffer shape disagrees with static sampling length')
    mask = rows['token_valid_mask']
    if mask.shape != tokens.shape or mask.dtype != jnp.bool_:
        raise ValueError('token_valid_mask must match token_buffer and be boolean')
    if rows['done'].shape != (batch,) or rows['done'].dtype != jnp.bool_:
        raise ValueError('done must be a boolean vector with one entry per row')
    positions = rows['next_position']
    if positions.shape != (batch,) or not np.issubdtype(positions.dtype, np.integer):
        raise ValueError('next_position must be an integer row vector')
    if rows['logits_buffer'] is not None:
        raise ValueError('Grouped decode does not retain full logits history')
    logprobs = rows['sampled_logprobs_buffer']
    if logprobs is not None and (logprobs.shape != tokens.shape or logprobs.dtype != jnp.float32):
        raise ValueError('sampled_logprobs_buffer must be None or float32 [rows,steps]')
    cache = rows['cache']
    if not isinstance(cache, Mapping) or not cache:
        raise ValueError('cache must contain at least one layer')
    for layer in cache.values():
        if not isinstance(layer, Mapping) or set(layer) != {'k', 'v', 'end_index'}:
            raise ValueError('Every cache layer requires k, v and end_index')
        key, value, end = layer['k'], layer['v'], layer['end_index']
        if (key.ndim != 4 or key.shape != value.shape or key.dtype != value.dtype
                or key.shape[0] != batch or key.shape[1] < width):
            raise ValueError('Cache k/v must agree on [rows,capacity,heads,width]')
        if end.shape != (batch,) or not np.issubdtype(end.dtype, np.integer):
            raise ValueError('Cache end_index must be an integer row vector')
    return batch


def pack_sampling_states(states: Sequence[Any]):
    """Validate concrete prefill states and keep scalar keys/clocks separate.

    Caller must also verify matching EOS IDs and rollout parameter versions,
    which are outside the sampler state. Per-row PRNG keys are rejected here.
    """
    if not states:
        raise ValueError('At least one sampling state is required')
    metadata = [SamplingStatic(*(_get(state, name) for name in SamplingStatic._fields))
                for state in states]
    static = metadata[0]
    if any(item != static for item in metadata[1:]):
        raise ValueError('Sampling static metadata differs between groups')
    _positive_int(static.total_sampling_steps, 'total_sampling_steps')
    _positive_int(static.num_input_tokens, 'num_input_tokens')
    if static.num_input_tokens >= static.total_sampling_steps:
        raise ValueError('Sampling requires at least one generated token slot')
    if static.forbidden_token_ids is not None and not isinstance(static.forbidden_token_ids, tuple):
        raise ValueError('forbidden_token_ids must be a hashable tuple or None')
    row_trees = [{name: _get(state, name) for name in ROW_FIELDS} for state in states]
    row_counts = [_validate_rows(rows, static) for rows in row_trees]
    if any(rows != row_counts[0] for rows in row_counts):
        raise ValueError('Sampling states have different row counts')
    counters = [_get(state, 'decoding_step') for state in states]
    steps = [_scalar_step(counter, static.total_sampling_steps) for counter in counters]
    if any(step != steps[0] for step in steps) or steps[0] < static.num_input_tokens:
        raise ValueError('Prepared groups must share the same post-prefill clock')
    if any(counter.dtype != counters[0].dtype for counter in counters):
        raise ValueError('Group scalar clock dtypes differ')
    keys = [_get(state, 'seed') for state in states]
    for key in keys:
        typed = jax.dtypes.issubdtype(key.dtype, jax.dtypes.prng_key)
        if (typed and key.shape != ()) or (not typed and (key.shape != (2,) or key.dtype != jnp.uint32)):
            raise ValueError('Each group must keep one scalar PRNG key, not per-row keys')
    if any(key.dtype != keys[0].dtype or key.shape != keys[0].shape for key in keys):
        raise ValueError('Group PRNG key types differ')
    return GroupedState(pack_rows(row_trees), jnp.stack(keys), jnp.stack(counters),
                        counters[0], static, len(states), row_counts[0])


def unpack_sampling_states(grouped: GroupedState, templates: Sequence[Any]):
    """Rebuild original sampler state types with their own keys and frozen clocks."""
    if len(templates) != grouped.num_groups:
        raise ValueError('One reconstruction template is required per original group')
    if (grouped.rows['token_buffer'].shape[0] != grouped.num_groups * grouped.rows_per_group
            or grouped.keys.shape[0] != grouped.num_groups
            or grouped.group_steps.shape != (grouped.num_groups,)):
        raise ValueError('Grouped state dimensions disagree with its group metadata')
    for template in templates:
        metadata = SamplingStatic(*(_get(template, name) for name in SamplingStatic._fields))
        if metadata != grouped.static:
            raise ValueError('Reconstruction template static metadata differs')
    rows = unpack_rows(grouped.rows, grouped.num_groups)
    output = []
    for index, (template, row) in enumerate(zip(templates, rows)):
        updates = dict(row, seed=grouped.keys[index], decoding_step=grouped.group_steps[index])
        if isinstance(template, Mapping):
            result = dict(template)
            result.update(updates)
        elif callable(getattr(template, 'replace', None)):
            result = template.replace(**updates)
        elif dataclasses.is_dataclass(template):
            result = dataclasses.replace(template, **updates)
        else:
            raise ValueError('State template must be a mapping or replaceable dataclass')
        output.append(result)
    return tuple(output)


def freeze_inactive_groups(previous: GroupedState, proposed: GroupedState):
    """Use PREVIOUS done flags to freeze stopped groups while common clock advances."""
    if (previous.static != proposed.static or previous.num_groups != proposed.num_groups
            or previous.rows_per_group != proposed.rows_per_group):
        raise ValueError('Proposed grouped state metadata differs')
    active = active_groups(previous.rows['done'], previous.num_groups)
    return proposed.replace(
        rows=select_active_rows(active, proposed.rows, previous.rows),
        keys=select_group_values(active, proposed.keys, previous.keys),
        group_steps=select_group_values(active, proposed.group_steps, previous.group_steps),
    )
