"""CPU orchestration coverage; tiny model fixtures are not TPU parity evidence."""
from __future__ import annotations

import contextlib
import copy
import types
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

import grouped_sampler as runner_module
from grouped_decode import make_grouped_decode
from sampler_phases import Prepared
from test_grouped_decode import SamplingState


def requests(count=2):
    return [dict(prompts=[f'{group}:{row}' for row in range(8)],
                 images=[{'group': group, 'row': row} for row in range(8)],
                 seed=6000 + group, return_logprobs=True, max_new_tokens=2,
                 forced_prompt_length=2, eos_tokens=[9], temperature=1.0, top_p=1.0)
            for group in range(count)]


@contextlib.contextmanager
def harness(*, mutation=None, mismatch_eos=False):
    """Exercise actual pack/decode with one tiny greedy step and fake phases."""
    events = []
    seen_requests = []
    sampler = types.SimpleNamespace(_flattened_model_state=[jnp.zeros((), jnp.float32)])

    def forward(params, tokens, positions, cache, valid):
        del params, tokens, positions, valid
        identity = cache['layer']['v'][:, 0, 0, 0].astype(jnp.int32)
        logits = jnp.where(jnp.arange(4)[None, :] == identity[:, None], 4.0, -4.0)
        return logits[:, None, :], {'layer': dict(cache['layer'], end_index=cache['layer']['end_index'] + 1)}

    def sample(logits, mode, temperature, top_p, top_k, forbidden, key, step):
        del mode, temperature, top_p, top_k, forbidden, step
        return jnp.argmax(logits[:, 0, :], axis=-1).astype(jnp.int32), key

    compiled_decode = make_grouped_decode(forward, sample)

    def factory(actual_sampler):
        assert actual_sampler is sampler
        events.append(('bind',))
        def decode(params, packed, eos_ids):
            events.append(('decode', packed.num_groups, packed.rows['token_buffer'].shape))
            result = compiled_decode(params, packed, eos_ids)
            if mutation == 'decode':
                sampler._flattened_model_state = [jnp.ones((), jnp.float32)]
            return result
        return decode

    def prepare(actual_sampler, **kwargs):
        assert actual_sampler is sampler
        group = int(kwargs['prompts'][0].split(':')[0])
        events.append(('prepare', group))
        seen_requests.append(kwargs)
        prompt_tokens = np.stack((np.full(8, group * 100), np.arange(8)), axis=1).astype(np.int32)
        token_buffer = jnp.zeros((8, 4), jnp.int32).at[:, :2].set(prompt_tokens).at[:, 2].set(group + 10)
        mask = jnp.zeros((8, 4), jnp.bool_).at[:, :3].set(True)
        cache = {'layer': {'k': jnp.zeros((8, 4, 1, 1), jnp.float32),
                           'v': jnp.full((8, 4, 1, 1), group, jnp.float32),
                           'end_index': jnp.full(8, 2, jnp.int32)}}
        state = SamplingState(decoding_step=jnp.int32(2), token_buffer=token_buffer,
            token_valid_mask=mask, next_position=jnp.full(8, 2, jnp.int32), cache=cache,
            done=jnp.zeros(8, jnp.bool_), logits_buffer=None,
            sampled_logprobs_buffer=jnp.zeros((8, 4), jnp.float32),
            seed=jax.random.PRNGKey(kwargs['seed']), total_sampling_steps=4,
            num_input_tokens=2, sampling_mode='greedy', temperature=1.0,
            top_p=1.0, top_k=None, forbidden_token_ids=None)
        if mutation == 'prepare' and group == 1:
            sampler._flattened_model_state = [jnp.ones((), jnp.float32)]
        eos_ids = jnp.asarray([10 if mismatch_eos and group == 1 else 9], jnp.int32)
        return Prepared(state, prompt_tokens, eos_ids)

    def finalize(actual_sampler, state, prompts, eos):
        assert actual_sampler is sampler
        group = int(prompts[0, 0]) // 100
        events.append(('finalize', group))
        # Deliberately do not inspect cache: output-only reconstruction is valid.
        return {'group': group, 'prompt_tokens': prompts.copy(),
                'completion_tokens': np.asarray(state.token_buffer[:, 2:]),
                'completion_logprobs': np.asarray(state.sampled_logprobs_buffer[:, 2:]),
                'completion_terminated': np.asarray(state.done),
                'clock': int(np.asarray(state.decoding_step)),
                'seed': np.asarray(state.seed), 'eos': np.asarray(eos)}

    with patch.object(runner_module, 'for_sampler', factory), \
         patch.object(runner_module, 'prepare', prepare), \
         patch.object(runner_module, 'finalize', finalize):
        runner = runner_module.GroupedSamplerRunner(sampler)
        yield types.SimpleNamespace(runner=runner, sampler=sampler, events=events,
                                    seen_requests=seen_requests)


class GroupedSamplerTest(unittest.TestCase):
    def test_real_pack_decode_output_order_timings_and_inputs(self):
        with harness() as env:
            inputs = requests()
            before = copy.deepcopy(inputs)
            output, timing = env.runner.generate_groups(inputs)
            self.assertEqual(inputs, before)
            self.assertEqual(env.events, [('bind',), ('prepare', 0), ('prepare', 1),
                                         ('decode', 2, (16, 4)), ('finalize', 0), ('finalize', 1)])
            for group, result in enumerate(output):
                self.assertEqual(result['group'], group)
                np.testing.assert_array_equal(result['prompt_tokens'][:, 0], np.full(8, group * 100))
                np.testing.assert_array_equal(result['completion_tokens'], np.tile([group + 10, group], (8, 1)))
                np.testing.assert_array_equal(result['completion_terminated'], np.zeros(8, bool))
                self.assertEqual(result['clock'], 3)
                np.testing.assert_array_equal(result['seed'], np.asarray(jax.random.PRNGKey(6000 + group)))
                self.assertTrue(np.isfinite(result['completion_logprobs']).all())
                self.assertIs(env.seen_requests[group]['images'], inputs[group]['images'])
                self.assertEqual(env.seen_requests[group], inputs[group])
            self.assertEqual(timing.keys(), {'groups', 'prefill_batch_size', 'decode_batch_size',
                'prefill_seconds', 'packing_seconds', 'decode_seconds', 'finalize_seconds', 'total_seconds'})
            self.assertEqual(timing['groups'], 2)
            self.assertEqual(timing['prefill_batch_size'], 8)
            self.assertEqual(timing['decode_batch_size'], 16)
            self.assertEqual(len(timing['prefill_seconds']), 2)
            for value in [*timing['prefill_seconds'], timing['packing_seconds'], timing['decode_seconds'],
                          timing['finalize_seconds'], timing['total_seconds']]:
                self.assertTrue(np.isfinite(value))
                self.assertGreaterEqual(value, 0)
            parts = sum(timing['prefill_seconds']) + timing['packing_seconds'] + timing['decode_seconds'] + timing['finalize_seconds']
            self.assertGreaterEqual(timing['total_seconds'], parts)

    def test_eos_mismatch_refuses_decode(self):
        with harness(mismatch_eos=True) as env:
            with self.assertRaisesRegex(ValueError, 'EOS IDs must match'):
                env.runner.generate_groups(requests())
            self.assertEqual(env.events, [('bind',), ('prepare', 0), ('prepare', 1)])

    def test_parameter_replacement_during_prefill_refuses_decode(self):
        with harness(mutation='prepare') as env:
            with self.assertRaisesRegex(RuntimeError, 'changed during prefill'):
                env.runner.generate_groups(requests())
            self.assertFalse(any(event[0] == 'decode' for event in env.events))

    def test_parameter_replacement_during_decode_refuses_results(self):
        with harness(mutation='decode') as env:
            with self.assertRaisesRegex(RuntimeError, 'changed during grouped decode'):
                env.runner.generate_groups(requests())
            self.assertEqual(sum(event[0] == 'decode' for event in env.events), 1)

    def test_bad_requests_are_rejected_before_any_prefill(self):
        cases = []
        cases.extend([[], requests(3)])
        for change in ({'prompts': 'one string'}, {'prompts': None}, {'prompts': ['short']},
                       {'row_seeds': [1] * 8}, {'seed': None}, {'seed': True},
                       {'seed': np.int64(6000)}, {'return_logprobs': False}):
            candidate = requests()
            candidate[1].update(change)  # Validate entire request set before work.
            cases.append(candidate)
        for candidate in cases:
            with self.subTest(candidate=candidate), harness() as env:
                with self.assertRaises(ValueError):
                    env.runner.generate_groups(candidate)
                self.assertEqual(env.events, [('bind',)])

    def test_request_objects_survive_failed_call(self):
        with harness(mismatch_eos=True) as env:
            inputs = requests()
            before = copy.deepcopy(inputs)
            with self.assertRaises(ValueError):
                env.runner.generate_groups(inputs)
            self.assertEqual(inputs, before)
            self.assertIs(env.seen_requests[0]['images'], inputs[0]['images'])


if __name__ == '__main__':
    unittest.main()
