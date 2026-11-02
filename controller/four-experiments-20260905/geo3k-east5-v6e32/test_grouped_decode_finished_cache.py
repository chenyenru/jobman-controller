"""CPU control oracle for isolated finished-group KV elision.

Use PYTHONPATH pointing to the existing Geo3K helper directory. This directory
must remain first on sys.path so grouped_decode is the isolated candidate.
These tests establish state/output semantics with a row-local fake model;
they do not establish real-model TPU numerical parity or a speed improvement.
"""
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

import grouped_decode as candidate
import test_grouped_decode as oracle
from grouped_state import pack_sampling_states, unpack_sampling_states

assert Path(candidate.__file__).resolve().parent == Path(__file__).resolve().parent


def assert_tree_equal(case, expected, actual, label):
    case.assertEqual(jax.tree.structure(expected), jax.tree.structure(actual), label)
    for a, b in zip(jax.tree.leaves(expected), jax.tree.leaves(actual)):
        case.assertEqual(a.dtype, b.dtype, label)
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=label)


class FinishedCacheTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sampler = oracle.production_oracle()
        cls.baseline = staticmethod(jax.jit(sampler._decode_fn))
        # Omission of the flag must retain the original strict full-state API.
        cls.strict = staticmethod(candidate.make_grouped_decode(oracle.model_forward, sampler._sample_token))
        cls.elided = staticmethod(candidate.make_grouped_decode(
            oracle.model_forward, sampler._sample_token, retain_finished_cache=False))
        cls.eos = jnp.asarray([18], jnp.int32)

    def test_strict_cache_parity_and_elided_observable_parity(self):
        for mode, top_p, initially_finished in (('greedy', 1.0, False),
                                                ('sample', 0.8, False),
                                                ('sample', 0.8, True)):
            label = f'{mode=} {top_p=} {initially_finished=}'
            with self.subTest(label=label):
                states = [oracle.initial(g, mode, top_p, None,
                          finished=initially_finished and g == 0) for g in range(2)]
                expected = [self.baseline(None, state, self.eos) for state in states]
                packed = pack_sampling_states(states)
                strict = unpack_sampling_states(self.strict(None, packed, self.eos), states)
                elided = unpack_sampling_states(self.elided(None, packed, self.eos), states)
                clocks = [int(state.decoding_step) for state in expected]
                self.assertLess(clocks[0], clocks[1], 'Fixture must contain a finished group beside a live group')
                for group, (want, full, observable) in enumerate(zip(expected, strict, elided)):
                    assert_tree_equal(self, want, full, label + f' strict group={group}')
                    assert_tree_equal(self, want.replace(cache=None), observable.replace(cache=None),
                                      label + f' non-cache group={group}')
                # The latest-finishing group remains live for every loop step,
                # so its full KV state is still exactly the independent oracle.
                assert_tree_equal(self, expected[1].cache, elided[1].cache, label + ' latest cache')
                # Completed groups may accumulate disposable KV work, including
                # an advancing cursor, without changing any observable state.
                early_expected = expected[0].cache['layer']
                early_actual = elided[0].cache['layer']
                self.assertTrue(np.all(np.asarray(early_actual['end_index']) > np.asarray(early_expected['end_index'])))
                self.assertFalse(np.array_equal(np.asarray(early_actual['k']), np.asarray(early_expected['k'])))
                if initially_finished:
                    assert_tree_equal(self, states[0].replace(cache=None), elided[0].replace(cache=None),
                                      'Initially completed group must remain unchanged outside disposable KV')

    def test_all_done_skips_updates_even_with_cache_elision(self):
        states = [oracle.initial(g, 'greedy', 1.0, None, logprobs=False, finished=True) for g in range(2)]
        for name, decode in (('strict', self.strict), ('elided', self.elided)):
            actual = unpack_sampling_states(decode(None, pack_sampling_states(states), self.eos), states)
            for group, (before, after) in enumerate(zip(states, actual)):
                assert_tree_equal(self, before, after, f'{name} all-done group={group}')

    def test_production_binding_explicitly_opts_out_of_finished_cache_retention(self):
        sampler = types.SimpleNamespace(_model_graphdef=object(), _sample_token=object())
        bound = object()
        with patch.dict(sys.modules, {'flax': types.SimpleNamespace(nnx=object())}), \
                patch.object(candidate, 'make_grouped_decode', return_value=bound) as factory:
            self.assertIs(candidate.for_sampler(sampler), bound)
        factory.assert_called_once()
        self.assertIs(factory.call_args.args[1], sampler._sample_token)
        self.assertEqual(factory.call_args.kwargs, {'retain_finished_cache': False})


if __name__ == '__main__':
    unittest.main()
