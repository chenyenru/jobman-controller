"""CPU tests for pure grouped state helpers; no trainer/model/TPU is launched.

Run with XLA_FLAGS=--xla_force_host_platform_device_count=8 JAX_PLATFORMS=cpu
for the additional ownership test. OriginalState/make_state are reusable fixtures.
"""
import dataclasses
import unittest

import jax
import jax.numpy as jnp
import numpy as np

import grouped_state as gs


@jax.tree_util.register_pytree_node_class
@dataclasses.dataclass(frozen=True)
class OriginalState:
    decoding_step: object
    token_buffer: object
    token_valid_mask: object
    next_position: object
    cache: object
    done: object
    logits_buffer: object
    sampled_logprobs_buffer: object
    seed: object
    total_sampling_steps: int
    num_input_tokens: int
    sampling_mode: str
    temperature: float
    top_p: float
    top_k: int | None
    forbidden_token_ids: tuple[int, ...] | None

    def replace(self, **updates):
        return dataclasses.replace(self, **updates)

    def tree_flatten(self):
        names = ('decoding_step', *gs.ROW_FIELDS, 'seed')
        children = tuple(getattr(self, name) for name in names)
        static = gs.SamplingStatic(*(getattr(self, name) for name in gs.SamplingStatic._fields))
        return children, static

    @classmethod
    def tree_unflatten(cls, static, children):
        names = ('decoding_step', *gs.ROW_FIELDS, 'seed')
        return cls(**dict(zip(names, children)), **static._asdict())


def make_state(group=0, batch=8, total_steps=10, cache_size=12, typed_keys=False):
    tokens = jnp.arange(batch * total_steps, dtype=jnp.int32).reshape(batch, total_steps) + 1000 * group
    keys = jnp.arange(batch * cache_size * 2 * 4, dtype=jnp.float32).reshape(batch, cache_size, 2, 4).astype(jnp.bfloat16)
    cache = {f'layer_{i}': {'k': keys + i + group, 'v': keys - i - group,
                           'end_index': jnp.full((batch,), 3, jnp.int32)} for i in range(2)}
    return OriginalState(
        decoding_step=jnp.int32(3), token_buffer=tokens,
        token_valid_mask=jnp.broadcast_to(jnp.arange(total_steps)[None, :] <= 3, tokens.shape),
        next_position=jnp.arange(batch, dtype=jnp.int32) + 7,
        cache=cache, done=jnp.zeros(batch, jnp.bool_), logits_buffer=None,
        sampled_logprobs_buffer=jnp.ones(tokens.shape, jnp.float32) * -group,
        seed=(jax.random.key(17 + group) if typed_keys else jax.random.PRNGKey(17 + group)),
        total_sampling_steps=total_steps, num_input_tokens=3, sampling_mode='top_p',
        temperature=1.0, top_p=1.0, top_k=None, forbidden_token_ids=None)


def assert_trees_equal(case, expected, actual):
    x, sx = jax.tree.flatten(expected, is_leaf=lambda value: value is None)
    y, sy = jax.tree.flatten(actual, is_leaf=lambda value: value is None)
    case.assertEqual(sx, sy)
    for a, b in zip(x, y):
        if a is None:
            case.assertIsNone(b)
        elif jax.dtypes.issubdtype(a.dtype, jax.dtypes.prng_key):
            np.testing.assert_array_equal(np.asarray(jax.random.key_data(a)), np.asarray(jax.random.key_data(b)))
        else:
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


class GroupedStateTest(unittest.TestCase):
    def test_nested_row_roundtrip_and_explicit_permutation(self):
        groups, rows = 4, 8
        trees = [{'token': jnp.arange(rows * 3).reshape(rows, 3) + group * 100,
                  'cache': {'k': jnp.full((rows, 5, 2, 4), group, jnp.bfloat16)},
                  'optional': None} for group in range(groups)]
        packed = gs.pack_rows(trees)
        for row in range(rows):
            for group in range(groups):
                np.testing.assert_array_equal(np.asarray(packed['token'][row * groups + group]),
                                              np.asarray(trees[group]['token'][row]))
        for expected, actual in zip(trees, gs.unpack_rows(packed, groups)):
            assert_trees_equal(self, expected, actual)
        grouped = jnp.stack([tree['token'] for tree in trees])
        np.testing.assert_array_equal(np.asarray(gs.group_major_to_packed(grouped)), np.asarray(packed['token']))
        np.testing.assert_array_equal(np.asarray(gs.packed_to_group_major(packed['token'], groups)), np.asarray(grouped))

    def test_row_helpers_are_jittable(self):
        a, b = jnp.arange(24).reshape(8, 3), jnp.arange(24).reshape(8, 3) + 100
        restored = jax.jit(lambda x, y: gs.unpack_rows(gs.pack_rows(({'x': x}, {'x': y})), 2))(a, b)
        np.testing.assert_array_equal(np.asarray(restored[0]['x']), np.asarray(a))
        np.testing.assert_array_equal(np.asarray(restored[1]['x']), np.asarray(b))

    def test_pack_sampling_states_retains_keys_clocks_and_metadata(self):
        states = tuple(make_state(group) for group in range(4))
        grouped = gs.pack_sampling_states(states)
        self.assertEqual((grouped.num_groups, grouped.rows_per_group), (4, 8))
        self.assertEqual(grouped.keys.shape, (4, 2))
        self.assertEqual(grouped.static.num_input_tokens, 3)
        self.assertEqual(int(grouped.decoding_step), 3)
        np.testing.assert_array_equal(np.asarray(grouped.group_steps), [3, 3, 3, 3])
        for expected, actual in zip(states, gs.unpack_sampling_states(grouped, states)):
            assert_trees_equal(self, expected, actual)

    def test_group_freeze_uses_previous_done_and_freezes_actual_clock(self):
        states = [make_state(group) for group in range(3)]
        states[0] = states[0].replace(done=jnp.ones(8, jnp.bool_))
        # A single finished row in an otherwise active group must still advance.
        states[1] = states[1].replace(done=states[1].done.at[2].set(True))
        previous = gs.pack_sampling_states(states)
        np.testing.assert_array_equal(np.asarray(gs.active_groups(previous.rows['done'], 3)), [False, True, True])
        def change(value):
            if value is None:
                return None
            return jnp.ones_like(value) if value.dtype == jnp.bool_ else value + 1
        proposed = previous.replace(
            rows=jax.tree.map(change, previous.rows, is_leaf=lambda x: x is None),
            keys=jax.vmap(lambda key: jax.random.fold_in(key, 4))(previous.keys),
            group_steps=previous.group_steps + 1, decoding_step=previous.decoding_step + 1)
        frozen = jax.jit(gs.freeze_inactive_groups)(previous, proposed)
        np.testing.assert_array_equal(np.asarray(frozen.group_steps), [3, 4, 4])
        self.assertEqual(int(frozen.decoding_step), 4)
        restored = gs.unpack_sampling_states(frozen, states)
        assert_trees_equal(self, states[0], restored[0])
        for group in (1, 2):
            self.assertEqual(int(restored[group].decoding_step), 4)
            np.testing.assert_array_equal(np.asarray(restored[group].token_buffer), np.asarray(states[group].token_buffer + 1))
            np.testing.assert_array_equal(np.asarray(restored[group].seed), np.asarray(proposed.keys[group]))
        # Group1 becomes entirely done in proposed, but this final step is kept.
        self.assertTrue(np.asarray(restored[1].done).all())

    def test_typed_group_keys_remain_scalar_keys(self):
        states = [make_state(group, typed_keys=True) for group in range(2)]
        grouped = gs.pack_sampling_states(states)
        self.assertEqual(grouped.keys.shape, (2,))
        new_keys = jax.vmap(lambda key: jax.random.fold_in(key, 2))(grouped.keys)
        selected = gs.select_group_values(jnp.array([False, True]), new_keys, grouped.keys)
        np.testing.assert_array_equal(np.asarray(jax.random.key_data(selected[0])), np.asarray(jax.random.key_data(states[0].seed)))
        np.testing.assert_array_equal(np.asarray(jax.random.key_data(selected[1])), np.asarray(jax.random.key_data(new_keys[1])))
        for a, b in zip(states, gs.unpack_sampling_states(grouped, states)):
            assert_trees_equal(self, a, b)

    def test_invalid_row_trees_fail_closed(self):
        a = jnp.zeros((8, 3))
        bad_groups = [(), ({'x': a}, {'y': a}), ({'x': a}, {'x': None}),
                      ({'x': a}, {'x': a.astype(jnp.int32)}),
                      ({'x': a}, {'x': jnp.zeros((4, 3))}),
                      ({'x': a, 'y': jnp.zeros((4,))},), ({'x': jnp.array(1)},),
                      ({'x': None},)]
        for groups in bad_groups:
            with self.subTest(groups=str(groups)[:80]), self.assertRaises(ValueError):
                gs.pack_rows(groups)
        for count in (0, -1, True, 3):
            with self.assertRaises(ValueError):
                gs.unpack_rows({'x': a}, count)
        with self.assertRaises(ValueError):
            gs.select_active_rows(jnp.array([True, False, True]), {'x': a}, {'x': a})

    def test_invalid_sampling_invariants_fail_closed(self):
        state = make_state()
        variants = [state.replace(decoding_step=jnp.int32(4)),
                    state.replace(decoding_step=jnp.int32(-1)),
                    state.replace(decoding_step=jnp.float32(3)),
                    state.replace(temperature=0.5),
                    state.replace(seed=jnp.stack([state.seed] * 8)),
                    state.replace(token_valid_mask=state.token_valid_mask.astype(jnp.int32)),
                    state.replace(done=jnp.zeros((8, 1), jnp.bool_)),
                    state.replace(logits_buffer=jnp.zeros((8, 10, 2))),
                    state.replace(next_position=state.next_position.astype(jnp.float32)),
                    state.replace(cache={'layer_0': {'k': state.cache['layer_0']['k']}})]
        for variant in variants:
            with self.assertRaises(ValueError):
                gs.pack_sampling_states((state, variant))
        with self.assertRaises(ValueError):
            gs.unpack_sampling_states(gs.pack_sampling_states((state,)), ())
        grouped = gs.pack_sampling_states((state,))
        with self.assertRaises(ValueError):
            gs.unpack_sampling_states(grouped, (state.replace(temperature=0.5),))
        with self.assertRaises(ValueError):
            gs.unpack_sampling_states(grouped.replace(rows_per_group=4), (state,))

    @unittest.skipUnless(jax.local_device_count() >= 8, 'requires forced eight CPU devices')
    def test_eight_device_ownership_survives_interleaved_pack(self):
        # Deliberately permute mesh device order; ownership follows shard indices.
        devices = np.roll(np.asarray(jax.local_devices()[:8], dtype=object), 3).reshape(8, 1)
        mesh = jax.sharding.Mesh(devices, ('fsdp', 'tp'))
        sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('fsdp', None, None))
        host = [np.arange(8 * 3 * 2, dtype=np.float32).reshape(8, 3, 2) + group * 1000 for group in range(4)]
        arrays = [jax.device_put(value, sharding) for value in host]
        packed = gs.pack_rows(arrays)
        self.assertTrue(packed.sharding.is_equivalent_to(sharding, 3))
        original_by_device = [{shard.device: shard for shard in value.addressable_shards} for value in arrays]
        for shard in packed.addressable_shards:
            expected = np.stack([np.asarray(group[shard.device].data) for group in original_by_device], axis=1).reshape(4, 3, 2)
            np.testing.assert_array_equal(np.asarray(shard.data), expected)
        restored = gs.unpack_rows(packed, 4)
        for value, expected in zip(restored, arrays):
            self.assertTrue(value.sharding.is_equivalent_to(expected.sharding, 3))
            for shard in value.addressable_shards:
                same_device = {s.device: s for s in expected.addressable_shards}[shard.device]
                self.assertEqual(shard.index, same_device.index)
                np.testing.assert_array_equal(np.asarray(shard.data), np.asarray(same_device.data))
        # Inspect compiled packing itself: a mathematically correct host copy or
        # all-to-all would pass value tests but defeat the intended device reuse.
        compiled = jax.jit(lambda *values: gs.pack_rows(values), out_shardings=sharding).lower(*arrays).compile()
        hlo = compiled.as_text().lower()
        for collective in ('all-to-all(', 'all-gather(', 'collective-permute('):
            self.assertNotIn(collective, hlo)


if __name__ == '__main__':
    unittest.main()
