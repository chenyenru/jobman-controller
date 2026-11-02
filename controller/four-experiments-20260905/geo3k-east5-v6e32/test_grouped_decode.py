"""Compare grouped decoding to the pinned sampler's independent decode loops.

A deterministic row-local fake model isolates batching, RNG, EOS, buffers and
state bookkeeping. This is not evidence of real model/TPU numerical parity.
"""
import ast
import dataclasses
import hashlib
from pathlib import Path
import types
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from grouped_decode import make_grouped_decode
from grouped_state import pack_sampling_states, unpack_sampling_states

SOURCE = Path(__file__).parent.parent / 'geo3k-profile-source/qwen3vl/sampler.py'
ROW_FIELDS = ('token_buffer', 'token_valid_mask', 'next_position', 'cache', 'done',
              'logits_buffer', 'sampled_logprobs_buffer')
STATIC_FIELDS = ('total_sampling_steps', 'num_input_tokens', 'sampling_mode',
                 'temperature', 'top_p', 'top_k', 'forbidden_token_ids')
DYNAMIC_FIELDS = ('decoding_step', *ROW_FIELDS, 'seed')


@jax.tree_util.register_pytree_node_class
class SamplingState:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)
    def replace(self, **kwargs):
        return SamplingState(**(self.__dict__ | kwargs))
    def tree_flatten(self):
        return tuple(getattr(self, k) for k in DYNAMIC_FIELDS), tuple(getattr(self, k) for k in STATIC_FIELDS)
    @classmethod
    def tree_unflatten(cls, static, children):
        return cls(**dict(zip(DYNAMIC_FIELDS, children)), **dict(zip(STATIC_FIELDS, static)))


def model_forward(params, last_tokens, positions, cache, mask):
    del params, mask
    ids = cache['layer']['v'][:, 0, 0, 0].astype(jnp.int32)
    pos = positions[0, :, 0]
    vocab = jnp.arange(19)[None, :]
    logits = -(vocab - ((last_tokens[:, 0] + ids) % 17)[:, None]) ** 2 / 9.0
    # Different groups finish at different times; individual rows finish before
    # their group does, and sampled pad-id0 must remain structurally valid.
    force_eos = pos >= (4 + ids // 8 + ids % 3)
    logits = jnp.where(force_eos[:, None], jnp.where(vocab == 18, 80.0, -80.0), logits)
    new_cache = {'layer': dict(cache['layer'], k=cache['layer']['k'] + last_tokens.reshape(-1, 1, 1, 1).astype(jnp.float32),
                                end_index=cache['layer']['end_index'] + 1)}
    return logits[:, None, :], new_cache


def production_oracle():
    source = SOURCE.read_text()
    assert hashlib.sha256(source.encode()).hexdigest() == '5aea22a0a35d36d63ffc9ec441497042c68289d423cdb3dcb1e6b2925ce061ba'
    parsed = ast.parse(source)
    selected = {'_categorical_per_row', '_fold_in_per_row', '_in_stable_nucleus',
                '_sample_unrestricted_top_p', '_stop_token_mask'}
    funcs = [node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name in selected]
    cls = next(node for node in parsed.body if isinstance(node, ast.ClassDef) and node.name == 'Qwen3VLSampler')
    funcs += [node for node in cls.body if isinstance(node, ast.FunctionDef)
              and node.name in {'_sample_token', '_decode_step', '_decode_fn'}]
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), *funcs], type_ignores=[])
    ast.fix_missing_locations(module)
    def merge(graph, params):
        del graph
        return lambda tokens, positions, pixels, vision, cache, mask: model_forward(params, tokens, positions, cache, mask)
    ns = {'jax': jax, 'jnp': jnp, 'np': np, '_SamplingState': SamplingState,
          'nnx': types.SimpleNamespace(merge=merge)}
    exec(compile(module, str(SOURCE), 'exec'), ns)
    obj = types.SimpleNamespace(_model_graphdef=None)
    for name in ('_sample_token', '_decode_step', '_decode_fn'):
        setattr(obj, name, types.MethodType(ns[name], obj))
    return obj


def initial(group, mode, top_p, top_k, logprobs=True, finished=False):
    rows, prompt, total = 8, 2, 12
    ids = jnp.arange(rows, dtype=jnp.int32) + group * rows
    tokens = jnp.zeros((rows, total), jnp.int32).at[:, :3].set(jnp.stack((ids % 17, ids % 3, ids % 5), axis=1))
    valid = jnp.zeros((rows, total), jnp.bool_).at[:, :3].set(True)
    valid = valid.at[::2, 0].set(False)
    return SamplingState(decoding_step=jnp.int32(prompt), token_buffer=tokens,
                         token_valid_mask=valid, next_position=jnp.full(rows, prompt, jnp.int32),
                         cache={'layer': {'k': jnp.zeros((rows, total, 1, 1), jnp.float32),
                                          'v': jnp.broadcast_to(ids.reshape(rows, 1, 1, 1).astype(jnp.float32), (rows, total, 1, 1)),
                                          'end_index': jnp.full(rows, prompt, jnp.int32)}},
                         done=jnp.full(rows, finished, jnp.bool_), logits_buffer=None,
                         sampled_logprobs_buffer=jnp.zeros((rows, total), jnp.float32) if logprobs else None,
                         seed=jax.random.PRNGKey(6000 + group), total_sampling_steps=total,
                         num_input_tokens=prompt, sampling_mode=mode, temperature=0.9,
                         top_p=top_p, top_k=top_k, forbidden_token_ids=(1,))


class GroupedDecodeTest(unittest.TestCase):
    def test_exact_state_against_original_independent_eight_row_loops(self):
        sampler = production_oracle()
        baseline = jax.jit(sampler._decode_fn)
        combined = make_grouped_decode(model_forward, sampler._sample_token)
        eos = jnp.array([18], jnp.int32)
        for mode, top_p, top_k in [('greedy', 1.0, None), ('sample', 1.0, None),
                                  ('sample', 0.8, None), ('sample', 0.85, 5)]:
            for count in (1, 2, 4):
                states = [initial(g, mode, top_p, top_k, finished=g == 1) for g in range(count)]
                expected = [baseline(None, state, eos) for state in states]
                result = combined(None, pack_sampling_states(states), eos)
                actual = unpack_sampling_states(result, states)
                for group, (a, b) in enumerate(zip(expected, actual)):
                    self.assertEqual(jax.tree.structure(a), jax.tree.structure(b))
                    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
                        np.testing.assert_array_equal(np.asarray(x), np.asarray(y),
                            err_msg=f'{mode=} {top_p=} {top_k=} {count=} {group=}')

    def test_no_logprobs_and_all_groups_already_done(self):
        sampler = production_oracle()
        states = [initial(g, 'greedy', 1.0, None, logprobs=False, finished=True) for g in range(4)]
        actual = unpack_sampling_states(make_grouped_decode(model_forward, sampler._sample_token)(
            None, pack_sampling_states(states), jnp.array([18], jnp.int32)), states)
        for a, b in zip(states, actual):
            for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
                np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


if __name__ == '__main__':
    unittest.main()
