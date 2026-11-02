"""CPU differential fixtures against the unchanged pinned sampler method.

The original method and phase adapter share fake encoding/prefill/decode
primitives, so these test extraction, argument/RNG routing and result semantics,
not numerical model or grouped-decode equivalence on a TPU.
"""
from __future__ import annotations

import ast
import contextlib
import copy
import importlib.util
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch

import numpy as np

import sampler_phases as phases


SOURCE = Path(__file__).resolve().parents[1] / 'geo3k-profile-source/qwen3vl/sampler.py'


def assert_tree_equal(test, left, right):
    if isinstance(left, dict):
        test.assertEqual(left.keys(), right.keys())
        for key in left:
            assert_tree_equal(test, left[key], right[key])
    elif isinstance(left, (list, tuple)):
        test.assertEqual(len(left), len(right))
        for x, y in zip(left, right):
            assert_tree_equal(test, x, y)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
        test.assertEqual(left.dtype, right.dtype)
    else:
        test.assertEqual(left, right)


@contextlib.contextmanager
def fixture(source_path=SOURCE, cache_size=512):
    """Load only unchanged method/helpers AST, without importing JAX or models."""
    tree = ast.parse(SOURCE.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name == 'Qwen3VLSampler')
    original = copy.deepcopy(next(node for node in cls.body
                                 if isinstance(node, ast.FunctionDef)
                                 and node.name == 'generate_with_tokens'))
    original.name = 'original_generate'
    helpers = [copy.deepcopy(node) for node in tree.body
               if isinstance(node, ast.FunctionDef)
               and node.name in {'_resolve_sampling_mode', '_trim_generated_row'}]
    module = types.ModuleType('qwen3vl.sampler')
    module.__file__ = str(source_path)
    calls = {'encode': [], 'vision': [], 'prefill': [], 'decode': 0, 'heartbeat': 0}

    def key(seed):
        return np.asarray([0, int(seed) & 0xffffffff], dtype=np.uint32)

    def normalize(images, rows):
        if images is None:
            return [[] for _ in range(rows)]
        if len(images) != rows:
            raise ValueError('image row count mismatch')
        return [[image] if not isinstance(image, list) else image for image in images]

    def encode(processor, prompts, image_lists, **kwargs):
        calls['encode'].append({'prompts': list(prompts), 'images': image_lists,
                                'kwargs': copy.deepcopy(kwargs)})
        rows = [list(map(int, prompt.split())) for prompt in prompts]
        longest = max(map(len, rows))
        if kwargs.get('padding') == 'max_length':
            width = max(longest, kwargs['max_length'])  # Never truncate real tokens.
        else:
            multiple = kwargs['pad_to_multiple_of']
            width = ((longest + multiple - 1) // multiple) * multiple
        ids = np.zeros((len(rows), width), dtype=np.int64)
        mask = np.zeros_like(ids, dtype=bool)
        for row, values in enumerate(rows):
            ids[row, -len(values):] = values
            mask[row, -len(values):] = True
        has_images = any(image_lists)
        return types.SimpleNamespace(input_tokens=ids, input_mask=mask,
            positions=np.zeros((3, len(rows), width), dtype=np.int32),
            pixel_values=np.ones((len(rows) * 2, 3), dtype=np.float32) if has_images else None,
            vision_grid=('raw-grid', len(rows)) if has_images else None)

    def pad_vision(pixels, grid, **kwargs):
        calls['vision'].append({'pixels': pixels.copy(), 'grid': grid, 'kwargs': kwargs.copy()})
        return np.pad(pixels, ((0, kwargs['target_patches'] - len(pixels)), (0, 0))), ('padded', kwargs)

    module.np = np
    module.jnp = np
    module.time = time
    module.jax = types.SimpleNamespace(random=types.SimpleNamespace(PRNGKey=key),
                                      vmap=lambda function: lambda values: np.stack([function(x) for x in values]))
    module.normalize_image_rows = normalize
    module.encode_batch = encode
    module.pad_vision_inputs = pad_vision
    module._log_rollout_stage = lambda *args, **kwargs: None
    module._block_until_ready = lambda value: None
    def heartbeat(*args, **kwargs):
        calls['heartbeat'] += 1
        return lambda: None
    module._start_rollout_heartbeat = heartbeat
    compiled = ast.fix_missing_locations(ast.Module(body=[
        ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0),
        *helpers, original], type_ignores=[]))
    exec(compile(compiled, str(SOURCE) + ':oracle', 'exec'), vars(module))

    class Sampler:
        def __init__(self):
            self._tokenizer = types.SimpleNamespace(eos_token_id=2, pad_token_id=0,
                decode=lambda tokens, skip_special_tokens: ','.join(str(x) for x in tokens if x not in {0, 2, 3}))
            self._processor = object()
            self._config = types.SimpleNamespace(vision_config='vision-config')
            self._cache_size = cache_size
            self._flattened_model_state = object()
            self.generate_with_tokens = types.MethodType(module.original_generate, self)

        def _prefill(self, **kwargs):
            calls['prefill'].append(copy.deepcopy(kwargs))
            ids = kwargs['input_ids']
            rows, width = ids.shape
            total = kwargs['total_sampling_steps']
            tokens = np.zeros((rows, total), dtype=np.int64)
            tokens[:, :width] = ids
            valid = np.zeros_like(tokens, dtype=bool)
            valid[:, :width] = kwargs['attention_mask']
            logps = (np.zeros_like(tokens, dtype=np.float64)
                     if kwargs['include_sampled_logprobs'] else None)
            seed = kwargs['seed']
            for row in range(rows):
                scalar = int(seed[-1] if seed.ndim == 1 else seed[row, -1])
                tokens[row, width] = 10 + (scalar + row) % 100
                valid[row, width] = True
                if logps is not None:
                    logps[row, width] = -0.125
            return types.SimpleNamespace(token_buffer=tokens, token_valid_mask=valid,
                sampled_logprobs_buffer=logps, seed=seed + np.uint32(17),
                num_input_tokens=width, total_sampling_steps=total,
                eos_ids=kwargs['eos_ids'].copy())

        def _compiled_decode_fn(self, model_state, state, eos_ids):
            assert model_state is self._flattened_model_state
            calls['decode'] += 1
            result = copy.deepcopy(state)
            width = result.num_input_tokens
            eos = int(eos_ids[0])
            for row in range(result.token_buffer.shape[0]):
                count = result.total_sampling_steps - width
                continuation = [int(result.token_buffer[row, width]), 0, eos, 777]
                if row % 3 == 1:
                    continuation = [continuation[0], 0, 888, eos]
                elif row % 3 == 2:
                    continuation = [continuation[0], 0, 555, 777]
                sequence = (continuation + [999] * count)[:count]
                result.token_buffer[row, width:] = sequence
                result.token_valid_mask[row, width:] = True
                if row % 3 == 1 and count > 2:
                    result.token_valid_mask[row, width + 2:] = False
                if result.sampled_logprobs_buffer is not None:
                    result.sampled_logprobs_buffer[row, width:] = -np.arange(1, count + 1) * .125
            return result

    qwen = types.ModuleType('qwen3vl')
    qwen.sampler = module
    with patch.dict(sys.modules, {'qwen3vl': qwen, 'qwen3vl.sampler': module}):
        yield types.SimpleNamespace(module=module, calls=calls, Sampler=Sampler)


class SamplerPhasesTest(unittest.TestCase):
    def compare(self, kwargs):
        with fixture() as env:
            old_sampler = env.Sampler()
            expected = old_sampler.generate_with_tokens(**copy.deepcopy(kwargs))
            old_prefill = copy.deepcopy(env.calls['prefill'][0])
            old_encode = copy.deepcopy(env.calls['encode'][0])
            new_sampler = env.Sampler()
            prepared = phases.prepare(new_sampler, **copy.deepcopy(kwargs))
            self.assertIsInstance(prepared, phases.Prepared)
            self.assertEqual(env.calls['decode'], 1)  # Only the original has decoded.
            assert_tree_equal(self, old_prefill, env.calls['prefill'][1])
            assert_tree_equal(self, old_encode, env.calls['encode'][1])
            decoded = new_sampler._compiled_decode_fn(new_sampler._flattened_model_state,
                                                       prepared.state, prepared.eos_ids)
            actual = phases.finalize(new_sampler, decoded, prepared.prompt_tokens, prepared.eos_ids)
            assert_tree_equal(self, expected, actual)
            self.assertEqual(env.calls['decode'], 2)
            self.assertEqual(env.calls['heartbeat'], 1)  # Adapter leaves decode ownership to caller.
            return actual, old_prefill, old_encode

    def test_full_result_and_scalar_rng_equal_original(self):
        result, prefill, encoding = self.compare(dict(
            prompts=['11 12', '13', '14 15 16'], max_new_tokens=4,
            forced_prompt_length=5, return_logprobs=True, seed=6003,
            temperature=.7, top_p=.95, top_k=-1))
        np.testing.assert_array_equal(prefill['seed'], np.asarray([0, 6003], dtype=np.uint32))
        self.assertEqual(prefill['seed'].shape, (2,))
        self.assertFalse(prefill['include_logits'])
        self.assertTrue(prefill['include_sampled_logprobs'])
        self.assertEqual(prefill['sampling_mode'], 'top_p')
        self.assertIsNone(prefill['top_k'])
        self.assertFalse(encoding['kwargs']['truncation'])
        self.assertEqual(encoding['kwargs']['padding_side'], 'left')
        self.assertIsNone(encoding['kwargs']['pad_to_multiple_of'])
        np.testing.assert_array_equal(result['prompt_tokens'][0], [0, 0, 0, 11, 12])
        self.assertEqual(result['completion_terminated'], [True, False, False])
        self.assertEqual([len(row) for row in result['completion_tokens']], [2, 2, 4])
        self.assertEqual(result['completion_tokens'][0][1], 0)  # Generated pad ID stays a token.
        self.assertEqual([len(row) for row in result['completion_logprobs']], [2, 2, 4])
        self.assertTrue(all(row.dtype == np.float32 for row in result['completion_logprobs']))

    def test_vision_padding_exact_and_custom_eos_forbidden_ids(self):
        result, prefill, _ = self.compare(dict(prompts=['11', '12'], images=['a', 'b'],
            max_new_tokens=4, forced_prompt_length=3, forced_vision_length=8,
            forced_vision_windows=4, forced_vision_hw=16, eos_tokens=[9, 10],
            forbidden_tokens=[21, 22], return_logprobs=True, seed=4, temperature=0))
        self.assertEqual(prefill['pixel_values'].shape, (8, 3))
        self.assertEqual(prefill['vision_grid'][1], {'target_patches': 8, 'target_windows': 4, 'target_hw': 16})
        np.testing.assert_array_equal(prefill['eos_ids'], [9, 10])
        self.assertEqual(prefill['forbidden_token_ids'], (21, 22))
        self.assertEqual(prefill['sampling_mode'], 'greedy')
        self.assertTrue(result['completion_terminated'][0])

    def test_original_defaults_and_logprob_none(self):
        result, prefill, encoding = self.compare({'prompts': '11 12'})
        self.assertIsNone(result['completion_logprobs'])
        self.assertEqual(prefill['seed'].shape, (2,))
        self.assertEqual(prefill['total_sampling_steps'], 228)
        self.assertEqual(encoding['kwargs']['pad_to_multiple_of'], 128)
        self.assertEqual(prefill['sampling_mode'], 'greedy')

    def test_explicit_row_seeds_are_preserved_without_becoming_default(self):
        _, prefill, _ = self.compare(dict(prompts=['11', '12'], max_new_tokens=4,
                                          forced_prompt_length=2, row_seeds=[20, 40]))
        np.testing.assert_array_equal(prefill['seed'], [[0, 20], [0, 40]])

    def test_single_token_limit_preserves_first_prefill_token(self):
        result, _, _ = self.compare(dict(prompts=['11', '12'], max_new_tokens=1,
                                        forced_prompt_length=2, return_logprobs=True))
        self.assertEqual([len(row) for row in result['completion_tokens']], [1, 1])
        self.assertEqual(result['completion_terminated'], [False, False])

    def test_validation_exceptions_match_before_any_prefill(self):
        cases = [dict(prompts=[]), dict(prompts=['11'], max_new_tokens=0),
                 dict(prompts=['11'], forced_prompt_length=0),
                 dict(prompts=['11'], temperature=-1), dict(prompts=['11'], top_p=2),
                 dict(prompts=['11', '12'], row_seeds=[1]),
                 dict(prompts=['11 12 13'], forced_prompt_length=2),
                 dict(prompts=['11'], forced_prompt_length=500, max_new_tokens=20),
                 dict(prompts=['11'], images=['a'], forced_vision_length=8),
                 dict(prompts=['11', '12'], images=['a'])]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), fixture() as env:
                with self.assertRaises(ValueError) as original:
                    env.Sampler().generate_with_tokens(**kwargs)
                with self.assertRaises(ValueError) as extracted:
                    phases.prepare(env.Sampler(), **kwargs)
                self.assertEqual(str(original.exception), str(extracted.exception))
                self.assertEqual(env.calls['prefill'], [])
                self.assertEqual(env.calls['decode'], 0)

    def test_unknown_keyword_is_rejected(self):
        with fixture() as env:
            with self.assertRaises(TypeError):
                phases.prepare(env.Sampler(), prompts=['11'], invented_argument=1)
            self.assertEqual(env.calls['prefill'], [])

    def test_source_hash_mismatch_refuses_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            changed = Path(tmp) / 'sampler.py'
            changed.write_bytes(SOURCE.read_bytes() + b'\n# modified\n')
            with fixture(changed) as env:
                with self.assertRaisesRegex(RuntimeError, 'SHA256 mismatch'):
                    phases.prepare(env.Sampler(), prompts=['11'])
                self.assertEqual(env.calls['prefill'], [])

    def test_prepared_state_owns_advanced_rng_and_does_not_decode(self):
        with fixture() as env:
            sampler = env.Sampler()
            prepared = phases.prepare(sampler, prompts=['11', '12'], seed=9123,
                                       max_new_tokens=4, forced_prompt_length=2)
            np.testing.assert_array_equal(prepared.state.seed, [17, 9140])
            self.assertEqual(prepared.state.seed.shape, (2,))
            self.assertEqual(env.calls['decode'], 0)
            self.assertEqual(env.calls['heartbeat'], 0)
            self.assertEqual(prepared.state.token_valid_mask[:, 2:].sum(), 2)

    def test_finalize_rejects_mismatched_group_rows(self):
        with fixture() as env:
            sampler = env.Sampler()
            prepared = phases.prepare(sampler, prompts=['11', '12'], max_new_tokens=4,
                                       forced_prompt_length=2)
            with self.assertRaisesRegex(ValueError, 'incompatible shapes'):
                phases.finalize(sampler, prepared.state, prepared.prompt_tokens[:1], prepared.eos_ids)
            self.assertEqual(env.calls['decode'], 0)

    def test_finalization_is_nonmutating(self):
        with fixture() as env:
            sampler = env.Sampler()
            prepared = phases.prepare(sampler, prompts=['11', '12'], max_new_tokens=4,
                                       forced_prompt_length=2, return_logprobs=True)
            decoded = sampler._compiled_decode_fn(sampler._flattened_model_state,
                                                   prepared.state, prepared.eos_ids)
            before = {name: value.copy() for name, value in vars(decoded).items()
                      if isinstance(value, np.ndarray)}
            prompts = prepared.prompt_tokens.copy()
            phases.finalize(sampler, decoded, prepared.prompt_tokens, prepared.eos_ids)
            for name, value in before.items():
                np.testing.assert_array_equal(value, getattr(decoded, name))
            np.testing.assert_array_equal(prompts, prepared.prompt_tokens)

    def test_production_width_and_larger_stress_width_match_original(self):
        # Production uses 1024 prompt + 2048 generation; 2048 + 2048 is stress.
        for prompt_width in (1024, 2048):
            with self.subTest(prompt_width=prompt_width), fixture(cache_size=prompt_width + 2048) as env:
                kwargs = dict(prompts=['11 12'] * 8, max_new_tokens=2048,
                              forced_prompt_length=prompt_width, return_logprobs=True,
                              seed=6007, temperature=1.0, top_p=1.0)
                expected = env.Sampler().generate_with_tokens(**kwargs)
                sampler = env.Sampler()
                prepared = phases.prepare(sampler, **kwargs)
                self.assertEqual(prepared.state.token_buffer.shape, (8, prompt_width + 2048))
                decoded = sampler._compiled_decode_fn(sampler._flattened_model_state,
                                                       prepared.state, prepared.eos_ids)
                actual = phases.finalize(sampler, decoded, prepared.prompt_tokens, prepared.eos_ids)
                assert_tree_equal(self, expected, actual)
                self.assertEqual(len(actual['completion_tokens'][2]), 2048)
                self.assertEqual(len(actual['completion_logprobs'][2]), 2048)

    def test_finalize_rejects_wrong_prompt_width(self):
        with fixture() as env:
            sampler = env.Sampler()
            prepared = phases.prepare(sampler, prompts=['11', '12'], max_new_tokens=4,
                                       forced_prompt_length=2)
            with self.assertRaisesRegex(ValueError, 'incompatible shapes'):
                phases.finalize(sampler, prepared.state, prepared.prompt_tokens[:, :1], prepared.eos_ids)


if __name__ == '__main__':
    unittest.main()
