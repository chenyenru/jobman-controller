"""CPU fixtures exercise original sampler AST and a row-local fake model.

No real-model or TPU numerical/performance claim. No production files changed.
"""
import ast
import contextlib
import copy
import json
from pathlib import Path
import tempfile
import types
import unittest

import jax
import jax.numpy as jnp
import numpy as np

import kv_replay as replay
import kv_update
from test_sampler_phases import fixture, SOURCE
from test_grouped_decode import SamplingState, production_oracle


@contextlib.contextmanager
def sampler_fixture(fault=None):
    with fixture(cache_size=3072) as env:
        namespace = vars(env.module)
        oracle = production_oracle()
        namespace.update(oracle._sample_token.__func__.__globals__)
        namespace.update(contextlib=contextlib, _SamplingState=SamplingState,
                         _block_until_ready=lambda value: jax.block_until_ready(value),
                         _start_rollout_heartbeat=lambda *args, **kwargs: lambda: None,
                         _log_rollout_stage=lambda *args, **kwargs: None)
        # Keep this module's audited source path after importing oracle globals.
        env.module.__file__ = str(SOURCE)
        env.module.model_lib = env.module
        env.module.update_kv_cache = kv_update.update_kv_cache
        tree = ast.parse(SOURCE.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Qwen3VLSampler')
        methods = [copy.deepcopy(n) for n in cls.body if isinstance(n, ast.FunctionDef)
                   and n.name in ('_prefill', '_prefill_model_fn', '_run_compiled_prefill_model')]
        module = ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module='__future__',
            names=[ast.alias(name='annotations')], level=0), *methods], type_ignores=[]))
        exec(compile(module, str(SOURCE) + ':replay_fixture', 'exec'), namespace)

        class Model:
            def init_cache(self, batch, capacity, dtype):
                return {'layer_0': {'k': jnp.zeros((batch, capacity, 1, 1), dtype),
                                    'v': jnp.zeros((batch, capacity, 1, 1), dtype),
                                    'end_index': jnp.zeros(batch, jnp.int32)}}

            def __call__(self, tokens, positions, pixels, vision, cache, mask, last_token_logits_only=False):
                del positions, pixels, vision, last_token_logits_only
                layer = cache['layer_0']
                values = tokens[:, :, None, None].astype(jnp.float32)
                k = namespace['update_kv_cache'](layer['k'], values, layer['end_index'])
                v = namespace['update_kv_cache'](layer['v'], values + 1, layer['end_index'])
                end = layer['end_index'] + tokens.shape[1]
                if kv_update.FAST_PATH and fault == 'cache':
                    k = k.at[0, 1024, 0, 0].add(jnp.where(end[0] == 1025, 1.0, 0.0))
                vocab = jnp.arange(19)[None, :]
                target = (tokens[:, -1] + 2) % 17
                logits = -(vocab - target[:, None]) ** 2 / 9.0
                logits = jnp.where((end >= 1026)[:, None], jnp.where(vocab == 18, 80.0, -80.0), logits)
                if kv_update.FAST_PATH and fault == 'logits':
                    logits = logits.at[0, 3].add(jnp.where(end[0] == 1024, .01, 0.0))
                if kv_update.FAST_PATH and fault == 'raise':
                    raise RuntimeError('simulated candidate compilation failure')
                return logits[:, None, :], {'layer_0': {'k': k, 'v': v, 'end_index': end}}

        namespace['nnx'] = types.SimpleNamespace(merge=lambda graph, params: Model())

        class Sampler(env.Sampler):
            _prefill = namespace['_prefill']
            _prefill_model_fn = namespace['_prefill_model_fn']
            _run_compiled_prefill_model = namespace['_run_compiled_prefill_model']
            _sample_token = namespace['_sample_token']
            _model = property(lambda self: Model())
            _dtype = property(lambda self: jnp.float32)
            def __init__(self):
                super().__init__()
                self._model_graphdef = object()
                self._flattened_model_state = [jnp.asarray([3.0])]
                self._prefill_mesh = None
                self._config = types.SimpleNamespace(vision_config=None, vocab_size=19)
                self._compiled_prefill_model_fn = object()  # Must never be changed or invoked.
                self._compiled_decode_fn = object()
                self._tokenizer.eos_token_id = 18
        yield Sampler(), env.calls


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.receipt = self.root / 'restored.json'
        self.receipt.write_text(json.dumps(dict(step=24, rollout_step=6, bytes=1234, sha256='a' * 64)))
        self.request = dict(prompts=['1 2'] * 8, seed=6000, images=None,
                            temperature=.9, top_p=.8, top_k=None, eos_tokens=[18],
                            max_new_tokens=2048, forced_prompt_length=1024, return_logprobs=True)
        self.flag = kv_update.FAST_PATH
        self.addCleanup(setattr, kv_update, 'FAST_PATH', self.flag)

    def run_case(self, fault=None, **options):
        with sampler_fixture(fault) as (sampler, calls):
            before = dict(vars(sampler))
            request_before = copy.deepcopy(self.request)
            kv_update.FAST_PATH = True
            report = replay.run_replay(sampler, self.request, self.root / (str(fault) + '.json'),
                                       receipt_path=self.receipt, **options)
            self.assertTrue(kv_update.FAST_PATH)
            self.assertEqual(set(vars(sampler)), set(before))
            for key in before:
                self.assertIs(vars(sampler)[key], before[key], key)
            self.assertEqual(self.request, request_before)
            self.assertEqual(len(calls['encode']), 1)
            self.assertTrue(report['parameters_unchanged'])
            self.assertTrue(report['kv_flag_restored'])
            self.assertEqual(report['jax_backend'], 'cpu')
            return report

    def test_exact_replay_uses_one_encoding_and_original_scalar_rng(self):
        report = self.run_case()
        self.assertEqual(report['status'], 'matched_completed')
        self.assertEqual(report['compared_decode_steps'], 2)
        self.assertIsNone(report['first_divergence'])
        self.assertEqual(report['scalar_seed'], 6000)
        self.assertEqual(report, json.loads((self.root / 'None.json').read_text()))

    def test_prefill_logits_difference_is_reported_without_decode(self):
        report = self.run_case('logits')
        diff = report['first_divergence']
        self.assertEqual(report['status'], 'divergence')
        self.assertEqual(report['compared_decode_steps'], 0)
        self.assertEqual(diff['phase'], 'prefill')
        self.assertEqual(diff['kv_write_range'], [0, 1024])
        self.assertTrue(diff['cache']['exact'])
        self.assertFalse(diff['logits']['exact'])
        self.assertEqual(diff['logits']['first_differences'][0]['first_index'], [0, 0, 3])

    def test_first_decode_cache_write_is_located_exactly(self):
        report = self.run_case('cache')
        diff = report['first_divergence']
        self.assertEqual(report['compared_decode_steps'], 1)
        self.assertEqual(diff['phase'], 'decode')
        self.assertEqual(diff['token_buffer_index'], 1025)
        self.assertEqual(diff['kv_write_range'], [1024, 1025])
        self.assertEqual(diff['cache']['first_differences'][0]['path'], "['layer_0']['k']")
        self.assertEqual(diff['cache']['first_differences'][0]['first_index'], [0, 1024, 0, 0])
        self.assertTrue(diff['logits']['exact'])

    def test_step_budget_is_inconclusive_and_does_not_shorten_request(self):
        report = self.run_case(max_decode_steps=0)
        self.assertEqual(report['status'], 'step_limit_reached')
        self.assertEqual(report['max_new_tokens'], 2048)

    def test_candidate_error_restores_flag_and_original_sampler(self):
        with sampler_fixture('raise') as (sampler, calls):
            before = dict(vars(sampler))
            kv_update.FAST_PATH = False
            with self.assertRaisesRegex(RuntimeError, 'simulated candidate'):
                replay.run_replay(sampler, self.request, self.root / 'failure.json', receipt_path=self.receipt)
            self.assertFalse(kv_update.FAST_PATH)
            self.assertFalse((self.root / 'failure.json').exists())
            for key, value in before.items():
                self.assertIs(getattr(sampler, key), value)

    def test_receipt_and_shortened_request_fail_before_sampling(self):
        with sampler_fixture() as (sampler, calls):
            bad = dict(self.request, max_new_tokens=128)
            with self.assertRaises(ValueError):
                replay.run_replay(sampler, bad, self.root / 'bad.json', receipt_path=self.receipt)
            with self.assertRaisesRegex(ValueError, 'expected restored'):
                replay.run_replay(sampler, self.request, self.root / 'wrong.json', receipt_path=self.receipt,
                                  expected_checkpoint_step=28)
            self.assertFalse(calls['encode'])

    def test_variant_context_restores_helper_binding_and_flags(self):
        baseline = types.SimpleNamespace(FAST_PATH=True, update_kv_cache=lambda *args: 'baseline')
        candidate = types.SimpleNamespace(FAST_PATH=False, update_kv_cache=lambda *args: 'candidate')
        original = lambda *args: 'original'
        model = types.SimpleNamespace(update_kv_cache=original)
        context = replay.make_variant_context(model, baseline, candidate)
        with context(False):
            self.assertIs(model.update_kv_cache, baseline.update_kv_cache)
            self.assertFalse(baseline.FAST_PATH)
        self.assertTrue(baseline.FAST_PATH)
        self.assertIs(model.update_kv_cache, original)
        with self.assertRaisesRegex(RuntimeError, 'probe'):
            with context(True):
                self.assertIs(model.update_kv_cache, candidate.update_kv_cache)
                self.assertTrue(candidate.FAST_PATH)
                raise RuntimeError('probe')
        self.assertFalse(candidate.FAST_PATH)
        self.assertIs(model.update_kv_cache, original)

    def test_separate_candidate_helper_is_used_without_changing_model_binding(self):
        with sampler_fixture() as (sampler, calls):
            module = __import__('qwen3vl.sampler', fromlist=['sampler'])
            original = module.update_kv_cache
            baseline_flag = kv_update.FAST_PATH
            candidate = types.SimpleNamespace(FAST_PATH=False)
            def update(cache, values, cursor):
                result = original(cache, values, cursor)
                if candidate.FAST_PATH and values.shape[1] == 1:
                    result = result.at[0, 1024, 0, 0].add(1.0)
                return result
            candidate.update_kv_cache = update
            context = replay.make_variant_context(module, kv_update, candidate)
            report = replay.run_replay(sampler, self.request, self.root / 'variant.json',
                receipt_path=self.receipt, variant_context=context)
            self.assertEqual(report['first_divergence']['phase'], 'decode')
            self.assertEqual(report['compared_decode_steps'], 1)
            self.assertIs(module.update_kv_cache, original)
            self.assertFalse(candidate.FAST_PATH)
            self.assertIs(kv_update.FAST_PATH, baseline_flag)

    def test_variant_binding_drift_fails_and_still_restores(self):
        baseline = types.SimpleNamespace(FAST_PATH=False, update_kv_cache=lambda *args: None)
        candidate = types.SimpleNamespace(FAST_PATH=False, update_kv_cache=lambda *args: None)
        original = lambda *args: 'original'
        model = types.SimpleNamespace(update_kv_cache=original)
        with self.assertRaisesRegex(RuntimeError, 'binding or flag changed'):
            with replay.make_variant_context(model, baseline, candidate)(True):
                model.update_kv_cache = original
        self.assertIs(model.update_kv_cache, original)
        self.assertFalse(candidate.FAST_PATH)

    def test_empty_array_comparison_refuses_with_clear_invariant(self):
        comparator = replay.Comparator()
        self.addCleanup(comparator.close)
        with self.assertRaisesRegex(ValueError, 'nonempty'):
            comparator(jnp.zeros((0,), jnp.float32), jnp.zeros((0,), jnp.float32))

    def test_metrics_handle_tuple_four_and_nonfinite_without_full_host_arrays(self):
        comparator = replay.Comparator()
        self.addCleanup(comparator.close)
        original = tuple(jnp.arange(8, dtype=jnp.float32) for _ in range(4))
        changed = list(original)
        changed[2] = changed[2].at[5].set(jnp.nan)
        result = comparator(original, tuple(changed))
        self.assertFalse(result['exact'])
        self.assertEqual(result['nonfinite_elements'], 1)
        self.assertEqual(result['first_differences'][0]['path'], '[2]')
        self.assertEqual(result['first_differences'][0]['first_index'], [5])
        json.dumps(result, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
