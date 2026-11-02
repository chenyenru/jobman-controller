"""CPU wrapper-control tests; benchmark/model numerics are tested separately."""
import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

SOURCE = Path(__file__).resolve().parents[1] / 'geo3k-profile-source/qwen3vl/grpo/runtime.py'


def raw_output(request):
    ids = [int(prompt) for prompt in request['prompts']]
    prompt_tokens = np.tile(np.asarray(ids, np.int32)[:, None], (1, 1024))
    tokens = [np.asarray([row, request['seed']], np.int32) for row in ids]
    logps = [np.asarray([-.1, -.2], np.float32) for _ in ids]
    return dict(texts=[f'{row}:{request["seed"]}' for row in ids], prompt_tokens=prompt_tokens,
                completion_tokens=tokens, completion_logprobs=logps,
                completion_terminated=[False] * 8, prompt_seq_len=1024)


@contextlib.contextmanager
def fixture(*, selected=32, behavior=None, splits=7, enabled=True):
    with tempfile.TemporaryDirectory() as temporary:
        events, original_calls, benchmark_calls, grouped_calls, tail_calls, shapes = [], [], [], [], [], []
        helper = types.ModuleType('kv_update')
        helper.FAST_PATH = True
        jax = types.ModuleType('jax')
        jax.process_count = lambda: 1
        jax.local_device_count = lambda: 8
        jax.device_count = lambda: 8
        jax.clear_caches = lambda: events.append(('clear_caches', helper.FAST_PATH))
        runtime = types.ModuleType('qwen3vl.grpo.runtime')
        runtime.__file__ = str(SOURCE)
        runtime.qwen3vl_vanilla_rollout = types.SimpleNamespace(Qwen3VLRolloutOutput=types.SimpleNamespace)
        def resolve(array, **caps):
            self_shape = np.asarray(array)
            assert self_shape.shape == (1, splits, 3)
            assert caps == {'max_patches': 8192, 'max_windows': 9, 'max_hw': 8192}
            return [tuple(int(x) for x in row) for row in self_shape[0]]
        runtime.resolve_actor_vision_padding_targets = resolve
        def original(*args):
            original_calls.append(args)
            events.append(('baseline_production',))
            # Original runtime changes these during chunking; wrapper restores.
            args[3].seed = -999
            args[0]._active_vision_padding_target = (999, 9, 999)
            if behavior == 'baseline_error':
                raise RuntimeError('baseline failed')
            return 'baseline'
        runtime.generate_in_chunks = original
        class Sampler:
            _flattened_model_state = ['original parameters']
            def generate_with_tokens(self, **request):
                tail_calls.append(request)
                events.append(('tail', int(request['prompts'][0]) // 8))
                return raw_output(request)
        sampler = Sampler()
        class Rollout:
            _sampler = sampler
            _parameters_released = False
            _active_vision_padding_target = (123, 4, 456)
            vision_hard_caps = (8192, 9, 8192)
            def effective_seed(self, seed):
                return seed + 10  # Prove routing goes through the wrapper's method.
            def measure_vision_shape(self, images):
                shapes.append(list(images))
                return (1024 + images[0]['id'], 9, 2048 + images[0]['id'])
            def set_vision_padding_target(self, target):
                self._active_vision_padding_target = target
            def pad_id(self):
                return 0
        rollout = Rollout()
        class Runner:
            def __init__(self, passed_sampler):
                assert passed_sampler is sampler
                self.sampler = passed_sampler
                events.append(('bind',))
            def generate_groups(self, requests):
                grouped_calls.append(requests)
                events.append(('grouped', int(requests[0]['prompts'][0]) // 8, len(requests)))
                if behavior == 'second_group_error' and len(grouped_calls) == 2:
                    raise RuntimeError('grouped production failed')
                if behavior == 'production_params':
                    sampler._flattened_model_state = ['changed in production']
                result = [raw_output(request) for request in requests]
                if behavior == 'short_output':
                    result.pop()
                if behavior == 'bad_logps':
                    result[0]['completion_logprobs'][0][-1] = np.nan
                return result, {'prefill_seconds': [0.] * len(requests), 'packing_seconds': 0.,
                                'decode_seconds': 0., 'finalize_seconds': 0., 'total_seconds': 0.}
        def benchmark(passed_sampler, requests, path, *, runner, kv_flag_getter):
            assert passed_sampler is sampler
            assert isinstance(runner, Runner)
            benchmark_calls.append(requests)
            events.append(('benchmark', kv_flag_getter()))
            rollout._active_vision_padding_target = (888, 9, 888)
            if behavior == 'benchmark_params':
                sampler._flattened_model_state = ['changed in benchmark']
            if behavior == 'benchmark_kv':
                helper.FAST_PATH = not helper.FAST_PATH
            if behavior in ('write_error', 'raise_after_params'):
                if behavior == 'raise_after_params':
                    sampler._flattened_model_state = ['changed then failed']
                raise OSError('report persistence failed')
            report = {'proposed_decode_batch_size': selected, 'promotion_performed': False,
                      'status': 'completed', 'safe_to_continue': behavior != 'unsafe_report',
                      'kv_fast_path': kv_flag_getter(), 'clock_injected': behavior == 'synthetic_clock'}
            if behavior == 'bad_report_kv':
                report['kv_fast_path'] = not report['kv_fast_path']
            Path(path).write_text(json.dumps(report))
            return report
        grpo = types.ModuleType('qwen3vl.grpo')
        grpo.runtime = runtime
        modules = {'jax': jax, 'kv_update': helper, 'qwen3vl': types.ModuleType('qwen3vl'),
                   'qwen3vl.grpo': grpo,
                   'grouped_sampler': types.SimpleNamespace(GroupedSamplerRunner=Runner),
                   'grouped_benchmark': types.SimpleNamespace(run_benchmark=benchmark)}
        env = {'GEO3K_BENCHMARK_GROUPED': '1' if enabled else '0', 'GEO3K_TOPOLOGY': 'v6e-8',
               'GEO3K_SHARED': temporary, 'GEO3K_DEPLOYMENT_TOKEN': 'a' * 32}
        config = types.SimpleNamespace(seed=6, max_tokens_to_generate=2048, max_prompt_length=1024,
            return_logprobs=True, temperature=1.0, top_p=1.0, top_k=-1, eos_tokens=[2, 3])
        prompts = [str(row) for row in range(8 * splits)]
        images = [{'id': row} for row in range(8 * splits)]
        host_config = object()
        with patch.dict(sys.modules, modules), patch.dict(os.environ, env), contextlib.redirect_stdout(io.StringIO()):
            spec = importlib.util.spec_from_file_location('grouped_tuning_test_module', Path(__file__).with_name('grouped_tuning.py'))
            tuning = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(tuning)
            installed = tuning.install()
            def invoke():
                return runtime.generate_in_chunks(rollout, prompts, images, config, splits, 6, host_config)
            yield types.SimpleNamespace(tuning=tuning, installed=installed, invoke=invoke,
                runtime=runtime, helper=helper, jax=jax, rollout=rollout, config=config, prompts=prompts,
                images=images, sampler=sampler, events=events, original_calls=original_calls,
                benchmark_calls=benchmark_calls, grouped_calls=grouped_calls, tail_calls=tail_calls,
                shapes=shapes, root=Path(temporary), host_config=host_config, original=original)


class GroupedTuningTest(unittest.TestCase):
    def test_opt_in_is_required(self):
        with fixture(enabled=False) as state:
            self.assertFalse(state.installed)
            self.assertIs(state.runtime.generate_in_chunks, state.original)

    def test_full_requests_and_order_with_original_eight_row_tail(self):
        with fixture() as state:
            original_images = copy.deepcopy(state.images)
            result = state.invoke()
            self.assertEqual(state.original_calls, [])
            self.assertEqual(len(state.benchmark_calls), 1)
            self.assertEqual(len(state.benchmark_calls[0]), 4)
            self.assertEqual([len(group) for group in state.grouped_calls], [4])
            self.assertEqual([request['prompts'][0] for request in state.tail_calls], ['32', '40', '48'])
            all_requests = [*state.grouped_calls[0], *state.tail_calls]
            for request, index in zip(state.benchmark_calls[0], (0, 2, 4, 6)):
                self.assertEqual(request, all_requests[index])
                self.assertIs(request['prompts'], all_requests[index]['prompts'])
                self.assertIs(request['images'], all_requests[index]['images'])
            for index, request in enumerate(all_requests):
                self.assertEqual(request['prompts'], state.prompts[index * 8:(index + 1) * 8])
                self.assertEqual(request['seed'], 6010 + index)
                self.assertEqual(request['max_new_tokens'], 2048)
                self.assertEqual(request['forced_prompt_length'], 1024)
                self.assertEqual(request['temperature'], 1.0)
                self.assertEqual(request['top_p'], 1.0)
                self.assertIsNone(request['top_k'])
                self.assertIsNone(request['row_seeds'])
                self.assertEqual(request['eos_tokens'], [2, 3])
                self.assertEqual(request['forced_vision_length'], 1024 + index * 8)
                self.assertEqual(request['forced_vision_windows'], 9)
                self.assertEqual(request['forced_vision_hw'], 2048 + index * 8)
                self.assertTrue(all(image is state.images[index * 8 + row] for row, image in enumerate(request['images'])))
            self.assertEqual(state.images, original_images)
            self.assertEqual(result.text, [f'{row}:{6010 + row // 8}' for row in range(56)])
            self.assertEqual(result.prompt_seq_len, 1024)
            self.assertEqual(result.left_padded_prompt_tokens.shape, (56, 1024))
            self.assertEqual(result.left_padded_prompt_tokens.dtype, np.int32)
            for row, tokens in enumerate(result.tokens):
                np.testing.assert_array_equal(tokens, [row, 6010 + row // 8])
                self.assertEqual(tokens.dtype, np.int32)
                self.assertEqual(result.logprobs[row].dtype, np.float32)
            self.assertEqual(result.terminated, [False] * 56)
            self.assertEqual(state.config.seed, 6)
            self.assertEqual(state.rollout._active_vision_padding_target, (123, 4, 456))
            self.assertTrue((state.root / ('grouped-decode-profile-' + 'a' * 32 + '.json')).is_file())
            state.invoke()
            self.assertEqual(len(state.benchmark_calls), 1)

    def test_benchmark_spreads_complete_original_chunks_without_reseeding(self):
        for splits, indices in ((4, (0, 1, 2, 3)), (5, (0, 1, 2, 4)),
                                (7, (0, 2, 4, 6)), (320, (0, 106, 212, 319))):
            with self.subTest(splits=splits), fixture(selected=8, splits=splits) as state:
                original_prompts = list(state.prompts)
                original_images = copy.deepcopy(state.images)
                self.assertEqual(state.invoke(), 'baseline')
                self.assertEqual(len(state.benchmark_calls), 1)
                requests = state.benchmark_calls[0]
                self.assertEqual(len(requests), 4)
                self.assertEqual(len({request['seed'] for request in requests}), 4)
                for request, index in zip(requests, indices):
                    self.assertEqual(request['prompts'], original_prompts[index * 8:(index + 1) * 8])
                    self.assertEqual(request['seed'], 6010 + index)
                    self.assertIsNone(request['row_seeds'])
                    self.assertEqual(request['max_new_tokens'], 2048)
                    self.assertEqual(request['forced_prompt_length'], 1024)
                    self.assertEqual(request['forced_vision_length'], 1024 + index * 8)
                    self.assertEqual(request['forced_vision_windows'], 9)
                    self.assertEqual(request['forced_vision_hw'], 2048 + index * 8)
                    self.assertTrue(all(image is state.images[index * 8 + row]
                                        for row, image in enumerate(request['images'])))
                self.assertEqual(state.prompts, original_prompts)
                self.assertEqual(state.images, original_images)
                self.assertIs(state.original_calls[0][1], state.prompts)
                self.assertIs(state.original_calls[0][2], state.images)
                self.assertEqual(state.config.seed, 6)
                self.assertEqual(state.grouped_calls, [])

    def test_sixteen_groups_preserve_nondivisible_tail(self):
        with fixture(selected=16) as state:
            state.invoke()
            self.assertEqual([len(group) for group in state.grouped_calls], [2, 2, 2])
            self.assertEqual(len(state.tail_calls), 1)
            self.assertEqual(state.tail_calls[0]['seed'], 6016)

    def test_zero_temperature_normalizes_sampling_controls(self):
        with fixture(selected=16) as state:
            state.config.temperature = 0.0
            state.config.top_p = .9
            state.config.top_k = 4
            state.invoke()
            for request in state.benchmark_calls[0]:
                self.assertEqual(request['temperature'], 0.0)
                self.assertIsNone(request['top_p'])
                self.assertIsNone(request['top_k'])
            self.assertEqual(state.config.top_p, .9)
            self.assertEqual(state.config.top_k, 4)

    def test_baseline_selection_does_not_repeat_benchmark_or_shape_work(self):
        with fixture(selected=8) as state:
            self.assertEqual(state.invoke(), 'baseline')
            measured = len(state.shapes)
            self.assertEqual(state.invoke(), 'baseline')
            self.assertEqual(len(state.shapes), measured)
            self.assertEqual(len(state.benchmark_calls), 1)
            self.assertEqual(state.grouped_calls, [])
            self.assertIn(('clear_caches', True), state.events)
            self.assertEqual(state.config.seed, 6)
            self.assertEqual(state.rollout._active_vision_padding_target, (123, 4, 456))

    def test_persistence_error_falls_back_only_before_production(self):
        with fixture(behavior='write_error') as state:
            self.assertEqual(state.invoke(), 'baseline')
            self.assertEqual(state.grouped_calls, [])
            self.assertIn(('clear_caches', True), state.events)
            self.assertEqual(state.config.seed, 6)
            self.assertEqual(state.rollout._active_vision_padding_target, (123, 4, 456))

    def test_unsafe_report_or_invariant_change_never_runs_production(self):
        for behavior in ('unsafe_report', 'benchmark_params', 'benchmark_kv', 'raise_after_params', 'bad_report_kv', 'synthetic_clock'):
            with self.subTest(behavior=behavior), fixture(behavior=behavior) as state:
                with self.assertRaises(RuntimeError):
                    state.invoke()
                self.assertEqual(state.original_calls, [])
                self.assertEqual(state.grouped_calls, [])
                self.assertEqual(state.tail_calls, [])
                self.assertEqual(state.config.seed, 6)
                self.assertEqual(state.rollout._active_vision_padding_target, (123, 4, 456))

    def test_invalid_proposal_never_runs_production(self):
        with fixture(selected=64) as state:
            with self.assertRaisesRegex(RuntimeError, 'invalid selection'):
                state.invoke()
            self.assertEqual(state.original_calls, [])
            self.assertEqual(state.grouped_calls, [])

    def test_partial_production_failure_is_not_replayed(self):
        with fixture(selected=16, behavior='second_group_error') as state:
            with self.assertRaisesRegex(RuntimeError, 'grouped production failed'):
                state.invoke()
            self.assertEqual([group[0]['prompts'][0] for group in state.grouped_calls], ['0', '16'])
            self.assertEqual(state.original_calls, [])
            self.assertEqual(state.tail_calls, [])
            self.assertEqual(state.config.seed, 6)
            self.assertEqual(state.rollout._active_vision_padding_target, (123, 4, 456))

    def test_production_invariant_or_output_failure_is_not_replayed(self):
        for behavior in ('production_params', 'short_output', 'bad_logps'):
            with self.subTest(behavior=behavior), fixture(behavior=behavior) as state:
                with self.assertRaises((RuntimeError, ValueError)):
                    state.invoke()
                self.assertEqual(state.original_calls, [])

    def test_unsupported_configuration_uses_original_without_benchmark(self):
        for change in ('topology', 'length', 'rows', 'source'):
            with self.subTest(change=change), fixture() as state:
                if change == 'topology':
                    state.jax.process_count = lambda: 8
                elif change == 'length':
                    state.config.max_tokens_to_generate = 128
                elif change == 'rows':
                    state.prompts.pop()
                elif change == 'source':
                    state.tuning._assert_pinned_sources = lambda: (_ for _ in ()).throw(ValueError('changed source'))
                self.assertEqual(state.invoke(), 'baseline')
                self.assertEqual(state.benchmark_calls, [])
                self.assertEqual(state.grouped_calls, [])

    def test_kv_outer_gate_runs_before_grouped_benchmark(self):
        with fixture() as state:
            state.helper.FAST_PATH = False
            grouped = state.runtime.generate_in_chunks
            def kv_outer(*args):
                state.events.append(('kv_selected',))
                state.helper.FAST_PATH = True
                return grouped(*args)
            state.runtime.generate_in_chunks = kv_outer
            state.invoke()
            self.assertLess(state.events.index(('kv_selected',)), state.events.index(('benchmark', True)))

    def test_baseline_exception_still_restores_seed_and_padding(self):
        with fixture(selected=8, behavior='baseline_error') as state:
            with self.assertRaisesRegex(RuntimeError, 'baseline failed'):
                state.invoke()
            self.assertEqual(state.config.seed, 6)
            self.assertEqual(state.rollout._active_vision_padding_target, (123, 4, 456))

    def test_actual_benchmark_api_persists_and_validates_wrapper_requests(self):
        # Actual benchmark control/report code with fake model outputs and real
        # CPU wall time. No assertion treats these timings as TPU performance.
        with fixture() as state:
            path = Path(__file__).with_name('grouped_benchmark.py')
            spec = importlib.util.spec_from_file_location('real_grouped_benchmark_for_test', path)
            benchmark = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(benchmark)
            with patch.dict(sys.modules, {'grouped_benchmark': benchmark}):
                result = state.invoke()
            report_path = state.root / ('grouped-decode-profile-' + 'a' * 32 + '.json')
            report = benchmark.load_report(report_path)
            self.assertEqual(report['status'], 'completed')
            self.assertTrue(report['safe_to_continue'])
            self.assertEqual([request['seed'] for request in report['requests']], [6010, 6012, 6014, 6016])
            self.assertEqual(report['kv_fast_path'], True)
            self.assertEqual(state.config.seed, 6)
            self.assertEqual(state.rollout._active_vision_padding_target, (123, 4, 456))
            if report['proposed_decode_batch_size'] == 8:
                self.assertEqual(result, 'baseline')
            else:
                self.assertEqual(result.text, [f'{row}:{6010 + row // 8}' for row in range(56)])


if __name__ == '__main__':
    unittest.main()
