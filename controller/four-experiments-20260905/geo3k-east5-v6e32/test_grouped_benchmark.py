"""CPU control tests with simulated time; these are NOT TPU speed measurements."""
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import grouped_benchmark as benchmark


class FakeClock:
    def __init__(self):
        self.value = 0.0

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


def requests():
    return [dict(prompts=[f'group{group}-row{row}' for row in range(8)],
                 images=[f'image{group}-{row}' for row in range(8)], seed=42000 + group,
                 max_new_tokens=2048, forced_prompt_length=1024, return_logprobs=True,
                 temperature=1.0, top_p=1.0, top_k=None, eos_tokens=[9],
                 forced_vision_length=8192, forced_vision_windows=9, forced_vision_hw=8192)
            for group in range(4)]


def output(request):
    seed = request['seed']
    prompts = np.arange(8 * 1024, dtype=np.int32).reshape(8, 1024) + seed
    tokens = [np.array([1, 2, 3], np.int32) for _ in range(8)]
    buffer = np.zeros((8, 3072), np.int32)
    buffer[:, :1024] = prompts
    buffer[:, 1024:1027] = tokens
    buffer[:, 1027] = 9
    valid = np.zeros(buffer.shape, bool)
    valid[:, :1028] = True
    return dict(texts=[f'{seed}:{row}' for row in range(8)], prompt_tokens=prompts,
                completion_tokens=tokens, completion_terminated=[True] * 8,
                completion_logprobs=[np.full(3, -.5, np.float32) for _ in range(8)],
                token_buffer=buffer, token_valid_mask=valid, prompt_seq_len=1024)


class FakeSampler:
    def __init__(self, clock):
        self.clock = clock
        self._flattened_model_state = [object()]
        self.calls = []
        self.hook = None

    def generate_with_tokens(self, **request):
        self.calls.append(request)
        self.clock.advance(.25 + (10 if len(self.calls) == 1 else 0))
        result = output(request)
        if self.hook:
            self.hook(result)
        return result


class FakeRunner:
    def __init__(self, sampler):
        self.sampler = sampler
        self.clock = sampler.clock
        self.calls = []
        self.counts = {16: 0, 32: 0}
        self.duration = {16: .4, 32: .6}
        self.hook = None

    def generate_groups(self, groups):
        size = len(groups) * 8
        count = self.counts[size]
        self.counts[size] += 1
        self.calls.append(groups)
        seconds = self.duration[size] + (20 if count == 0 else 0)
        self.clock.advance(seconds)
        outputs = [output(request) for request in groups]
        if self.hook:
            self.hook(size, outputs)
        prefill = [.02] * len(groups)
        timings = dict(prefill_seconds=prefill, packing_seconds=.01,
                       decode_seconds=seconds - sum(prefill) - .02,
                       finalize_seconds=.01, total_seconds=seconds)
        return outputs, timings


class GroupedBenchmarkTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'report.json'
        self.clock = FakeClock()
        self.sampler = FakeSampler(self.clock)
        self.runner = FakeRunner(self.sampler)
        self.flag = [True]
        self.inputs = requests()

    def run_benchmark(self):
        return benchmark.run_benchmark(self.sampler, self.inputs, self.path,
                                       runner=self.runner, clock=self.clock,
                                       kv_flag_getter=lambda: self.flag[0])

    def test_warmup_three_repeats_same_requests_and_persisted_proposal(self):
        before = copy.deepcopy(self.inputs)
        report = self.run_benchmark()
        self.assertEqual(report['status'], 'completed')
        self.assertTrue(report['safe_to_continue'])
        self.assertFalse(report['promotion_performed'])
        self.assertEqual(report['proposed_decode_batch_size'], 32)
        self.assertEqual(report, benchmark.load_report(self.path))
        self.assertEqual(len(self.sampler.calls), 16)  # Four groups*(warm+three repeats).
        self.assertEqual(self.runner.counts, {16: 8, 32: 4})
        self.assertEqual(self.inputs, before)
        for index, call in enumerate(self.sampler.calls):
            self.assertEqual(call, self.inputs[index % 4])
        for subset in self.runner.calls:
            for request in subset:
                self.assertEqual(request, self.inputs[request['seed'] - 42000])
        for variant in report['variants']:
            self.assertEqual(len(variant['measurements']), 3)
            self.assertGreater(variant['warmup']['seconds'], variant['median_seconds'])
            for measured in variant['measurements']:
                self.assertTrue(measured['parity']['full_token_buffer_checked'])
                self.assertTrue(measured['parity']['full_valid_mask_checked'])
                self.assertEqual(measured['parity']['max_abs_logprob_error'], 0)
        self.assertIsNone(report['variants'][0]['measurements'][0]['calls'][0]['phases']['decode_seconds'])
        self.assertEqual(len(report['variants'][1]['measurements'][0]['calls']), 2)
        self.assertEqual(len(report['variants'][2]['measurements'][0]['calls'][0]['phases']['prefill_seconds']), 4)

    def test_sampling_provenance_records_effective_controls_and_default_eos(self):
        self.sampler._tokenizer = SimpleNamespace(eos_token_id=11)
        self.inputs[0].update(temperature=0.0, top_p=.9, top_k=12, eos_tokens=[],
                              forbidden_tokens=[0, 2])
        self.inputs[1].update(temperature=1.0, top_p=None, top_k=-1, eos_tokens=None)
        self.inputs[2].update(temperature=.7, top_p=None, top_k=5, eos_tokens=[9, 11])
        before = copy.deepcopy(self.inputs)
        report = self.run_benchmark()
        controls = [request['sampling'] for request in report['requests']]
        self.assertEqual(controls[0], dict(temperature=0.0, top_p=.9, top_k=12,
            eos_tokens=[11], eos_source='sampler_default', forbidden_tokens=[0, 2],
            return_logprobs=True, effective_mode='greedy', effective_top_p=1.0,
            effective_top_k=None))
        self.assertEqual(controls[1]['effective_mode'], 'greedy')
        self.assertIsNone(controls[1]['effective_top_k'])
        self.assertEqual(controls[1]['eos_tokens'], [11])
        self.assertEqual(controls[2]['effective_mode'], 'top_p')
        self.assertEqual(controls[2]['effective_top_p'], 1.0)
        self.assertEqual(controls[2]['effective_top_k'], 5)
        self.assertEqual(controls[2]['eos_tokens'], [9, 11])
        self.assertEqual(controls[2]['eos_source'], 'request')
        self.assertEqual(self.inputs, before)
        self.assertEqual(report, benchmark.load_report(self.path))

    def test_exact_local_receipt_identity_excludes_credentials_and_directory_scans(self):
        token = 'a' * 32
        receipt_path = Path(self.directory.name) / ('fleet-restored-' + token + '.json')
        identity = dict(step=20, rollout_step=5, bytes=19106621440, sha256='b' * 64,
                        transport='huggingface', repo_id='owner/checkpoints', revision='c' * 40,
                        filename='production/checkpoint-000020.tar', region='us-east5')
        receipt_path.write_text(json.dumps(dict(identity, token='private-credential',
                                                arbitrary={'secret': 'nested-secret'})))
        environment = dict(GEO3K_SHARED=self.directory.name, GEO3K_DEPLOYMENT_TOKEN=token,
                           GEO3K_RECOVERY_STEP='20', GEO3K_RECOVERY_ROLLOUT_STEP='5',
                           HF_TOKEN='environment-credential')
        with patch.dict(os.environ, environment, clear=True), \
                patch.object(Path, 'iterdir', side_effect=AssertionError('no directory scans')), \
                patch.object(Path, 'glob', side_effect=AssertionError('no directory scans')), \
                patch.object(Path, 'rglob', side_effect=AssertionError('no directory scans')):
            report = self.run_benchmark()
        checkpoint = report['provenance']['checkpoint']
        canonical = json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()
        self.assertEqual(checkpoint['status'], 'available')
        self.assertEqual(checkpoint['identity'], identity)
        self.assertEqual(checkpoint['identity_sha256'], hashlib.sha256(canonical).hexdigest())
        self.assertTrue(checkpoint['recovery_counters_match'])
        self.assertEqual(checkpoint['file'], receipt_path.name)
        persisted = self.path.read_text()
        for secret in ('private-credential', 'nested-secret', 'environment-credential'):
            self.assertNotIn(secret, persisted)
        self.assertEqual(report['proposed_decode_batch_size'], 32)

    def test_receipt_absence_invalid_size_and_counter_mismatch_are_explicit(self):
        receipt_path = Path(self.directory.name) / 'exact-restore.json'
        environment = dict(GEO3K_RECOVERY_RECEIPT_FILE=str(receipt_path),
                           GEO3K_RECOVERY_STEP='20', GEO3K_RECOVERY_ROLLOUT_STEP='5')
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(benchmark._checkpoint_provenance()['status'], 'unavailable')
        with patch.dict(os.environ, environment, clear=True):
            self.assertEqual(benchmark._checkpoint_provenance()['reason'], 'FileNotFoundError')
            receipt_path.write_text('{not-json: secret-receipt-content}')
            invalid = benchmark._checkpoint_provenance()
            self.assertEqual(invalid['reason'], 'JSONDecodeError')
            self.assertNotIn('secret-receipt-content', json.dumps(invalid))
            receipt_path.write_text('x' * (benchmark.MAX_RECEIPT_BYTES + 1))
            self.assertEqual(benchmark._checkpoint_provenance()['reason'], 'ValueError')
            receipt_path.write_text(json.dumps(dict(step=24, rollout_step=6, bytes=100, sha256='d' * 64)))
            mismatch = benchmark._checkpoint_provenance()
            self.assertEqual(mismatch['status'], 'counter_mismatch')
            self.assertFalse(mismatch['recovery_counters_match'])
            self.assertEqual(mismatch['identity']['step'], 24)
            self.assertEqual(mismatch['expected_recovery_counters'], {'step': 20, 'rollout_step': 5})
        with patch.dict(os.environ, {'GEO3K_RECOVERY_RECEIPT_FILE': str(receipt_path.with_suffix('.key'))}, clear=True), \
                patch.object(benchmark, '_read_bounded', side_effect=AssertionError('not a receipt')):
            self.assertEqual(benchmark._checkpoint_provenance()['status'], 'unavailable')

    def test_source_hashes_use_loaded_module_paths_and_exact_original_model(self):
        package = Path(self.directory.name) / 'source' / 'qwen3vl'
        (package / 'grpo').mkdir(parents=True)
        runtime = package / 'grpo' / 'runtime.py'
        source_model = package / 'model.py'
        overlay_model = Path(self.directory.name) / 'loaded-model.py'
        helper = Path(self.directory.name) / 'loaded-kv-update.py'
        sampler = package / 'sampler.py'
        files = {runtime: b'original runtime', source_model: b'original model',
                 overlay_model: b'loaded overlay model', helper: b'loaded KV helper',
                 sampler: b'loaded sampler'}
        for path, contents in files.items():
            path.write_bytes(contents)
        modules = {'qwen3vl.grpo.runtime': SimpleNamespace(__file__=str(runtime)),
                   'qwen3vl.model': SimpleNamespace(__file__=str(overlay_model)),
                   'qwen3vl.sampler': SimpleNamespace(__file__=str(sampler)),
                   'kv_update': SimpleNamespace(__file__=str(helper))}
        with patch.dict(benchmark.sys.modules, modules):
            hashes = benchmark._source_provenance()
        for name, path in (('runtime', runtime), ('source_model', source_model),
                           ('loaded_model', overlay_model), ('kv_update', helper), ('sampler', sampler)):
            self.assertEqual(hashes[name]['sha256'], hashlib.sha256(files[path]).hexdigest())
            self.assertEqual(hashes[name]['bytes'], len(files[path]))
            self.assertEqual(hashes[name]['file'], path.name)
        self.assertEqual(hashes['source_model']['origin'], 'immutable_source_path')
        self.assertEqual(hashes['kv_update']['origin'], 'loaded_module')
        benchmark_bytes = Path(benchmark.__file__).read_bytes()
        self.assertEqual(hashes['grouped_benchmark']['sha256'], hashlib.sha256(benchmark_bytes).hexdigest())
        self.assertEqual(hashes['grouped_benchmark']['origin'], 'executing_module')

    def test_metadata_read_cost_is_outside_measured_generation(self):
        original = benchmark._read_bounded
        reads = []
        def expensive_read(path, limit):
            reads.append(path)
            self.clock.advance(100.0)
            return original(path, limit)
        with patch.dict(os.environ, {}, clear=True), patch.object(benchmark, '_read_bounded', expensive_read):
            report = self.run_benchmark()
        self.assertGreaterEqual(len(reads), 8)
        self.assertEqual(report['proposed_decode_batch_size'], 32)
        for variant, expected in zip(report['variants'], (1.0, .8, .6)):
            self.assertAlmostEqual(variant['median_seconds'], expected, places=9)
            for measured in variant['measurements']:
                self.assertAlmostEqual(measured['seconds'], expected, places=9)

    def test_provenance_reads_and_token_lists_are_bounded(self):
        path = Path(self.directory.name) / 'bounded.py'
        path.write_bytes(b'12345678')
        with self.assertRaises(ValueError):
            benchmark._read_bounded(path, 7)
        self.assertEqual(benchmark._read_bounded(path, 8), b'12345678')
        with patch.dict(benchmark.sys.modules, {'kv_update': SimpleNamespace(__file__=str(path))}), \
                patch.object(benchmark, 'MAX_SOURCE_BYTES', 7):
            self.assertEqual(benchmark._source_provenance()['kv_update']['status'], 'unavailable')
        controls = benchmark._sampling_provenance(dict(eos_tokens=list(range(257)),
            temperature=np.float64(.5), top_p=np.float64(.9), top_k=np.int64(10)), self.sampler)
        self.assertEqual(controls['eos_tokens']['count'], 257)
        self.assertIn('unavailable', controls['eos_tokens'])
        self.assertEqual(controls['temperature'], .5)
        json.dumps(controls, allow_nan=False)
        self.assertIn('unavailable', benchmark._scalar_control(np.nan))

    def test_full_buffer_difference_disqualifies_even_when_trimmed_outputs_match(self):
        self.runner.hook = lambda size, values: values[0]['token_buffer'].__setitem__((0, -1), 7) if size == 32 else None
        report = self.run_benchmark()
        self.assertEqual(report['proposed_decode_batch_size'], 16)
        parity = report['variants'][2]['measurements'][0]['parity']
        self.assertFalse(parity['passed'])
        self.assertIn('token_buffer', parity['reason'])

    def test_exact_text_termination_tokens_and_finite_logprobs_gate(self):
        expected = [output(request) for request in self.inputs]
        for kind in ('text', 'termination', 'token', 'prompt', 'nan', 'error', 'missing_buffer'):
            candidate = copy.deepcopy(expected)
            if kind == 'text': candidate[0]['texts'][0] += 'different'
            if kind == 'termination': candidate[0]['completion_terminated'][0] = False
            if kind == 'token': candidate[0]['completion_tokens'][0][0] = 10
            if kind == 'prompt': candidate[0]['prompt_tokens'][0, 0] = 10
            if kind == 'nan': candidate[0]['completion_logprobs'][0][0] = np.nan
            if kind == 'error': candidate[0]['completion_logprobs'][0][0] += 2e-6
            if kind == 'missing_buffer': candidate[0].pop('token_buffer')
            with self.subTest(kind=kind):
                self.assertFalse(benchmark.compare_outputs(expected, candidate)['passed'])
        candidate = copy.deepcopy(expected)
        candidate[0]['completion_logprobs'][0][0] += 5e-7
        self.assertTrue(benchmark.compare_outputs(expected, candidate)['passed'])

    def test_candidate_exception_aborts_larger_cases_and_falls_back(self):
        def fail(size, values):
            raise RuntimeError('simulated candidate failure')
        self.runner.hook = fail
        report = self.run_benchmark()
        self.assertEqual(report['status'], 'candidate_failed')
        self.assertTrue(report['safe_to_continue'])
        self.assertEqual(report['proposed_decode_batch_size'], 8)
        self.assertEqual(self.runner.counts[32], 0)
        self.assertEqual(report, benchmark.load_report(self.path))

    def test_larger_candidate_exception_discards_any_earlier_proposal(self):
        def fail(size, values):
            if size == 32:
                raise RuntimeError('simulated larger candidate OOM')
        self.runner.hook = fail
        report = self.run_benchmark()
        self.assertEqual(report['status'], 'candidate_failed')
        self.assertEqual(len(report['variants'][1]['measurements']), 3)
        self.assertEqual(report['proposed_decode_batch_size'], 8)

    def test_runner_cannot_silently_use_another_sampler(self):
        self.runner.sampler = FakeSampler(self.clock)
        with self.assertRaises(benchmark.BenchmarkInvariantError):
            self.run_benchmark()
        self.assertFalse(self.sampler.calls)

    def test_kv_or_parameter_change_requires_caller_attention(self):
        for kind in ('kv', 'parameters'):
            with self.subTest(kind=kind):
                self.path = Path(self.directory.name) / (kind + '.json')
                self.clock = FakeClock()
                self.sampler = FakeSampler(self.clock)
                self.runner = FakeRunner(self.sampler)
                self.flag[0] = True
                def change(size, values):
                    if kind == 'kv': self.flag[0] = False
                    else: self.sampler._flattened_model_state = [object()]
                self.runner.hook = change
                report = self.run_benchmark()
                self.assertEqual(report['status'], 'invariant_changed')
                self.assertFalse(report['safe_to_continue'])
                self.assertEqual(report['proposed_decode_batch_size'], 8)
                if kind == 'kv': self.assertFalse(self.flag[0])  # Benchmark never restores external state.

    def test_invalid_baseline_never_recommends_a_candidate(self):
        self.sampler.hook = lambda value: value['completion_logprobs'][0].__setitem__(0, np.nan)
        report = self.run_benchmark()
        self.assertEqual(report['status'], 'baseline_failed')
        self.assertFalse(report['safe_to_continue'])
        self.assertEqual(report['proposed_decode_batch_size'], 8)
        self.assertFalse(self.runner.calls)

    def test_strict_speed_threshold_and_recomputed_report_validation(self):
        parity = dict(passed=True, max_abs_logprob_error=0.0, logprob_atol=1e-6)
        variant = dict(warmup={'parity': parity}, measurements=[dict(seconds=.95, parity=parity) for _ in range(3)])
        self.assertFalse(benchmark._eligible(variant, 1.0))
        variant['measurements'][1]['seconds'] = .949
        self.assertFalse(benchmark._eligible(variant, 1.0))  # One fast repeat cannot change the median.
        variant['measurements'][0]['seconds'] = .949
        self.assertTrue(benchmark._eligible(variant, 1.0))
        report = self.run_benchmark()
        modified = copy.deepcopy(report)
        modified['variants'][2]['measurements'][0]['parity']['max_abs_logprob_error'] = .01
        with self.assertRaises(benchmark.ReportValidationError): benchmark.validate_report(modified)
        modified = copy.deepcopy(report)
        modified['proposed_decode_batch_size'] = 16
        with self.assertRaises(benchmark.ReportValidationError): benchmark.validate_report(modified)

    def test_existing_report_and_persistence_failures_return_no_proposal(self):
        self.path.write_text('existing result')
        with self.assertRaises(FileExistsError): self.run_benchmark()
        self.assertFalse(self.sampler.calls)
        self.assertEqual(self.path.read_text(), 'existing result')
        self.path.unlink()
        with patch.object(benchmark, '_persist_report', side_effect=OSError('simulated disk failure')):
            with self.assertRaises(OSError): self.run_benchmark()
        self.assertFalse(self.path.exists())

    def test_request_contract_rejects_shortened_or_reseeded_cases(self):
        for field, value in (('max_new_tokens', 128), ('forced_prompt_length', 512),
                             ('row_seeds', list(range(8))), ('seed', None), ('return_logprobs', False)):
            requests_copy = copy.deepcopy(self.inputs)
            requests_copy[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                benchmark.run_benchmark(self.sampler, requests_copy, self.path,
                                        runner=self.runner, clock=self.clock,
                                        kv_flag_getter=lambda: True)
        self.assertFalse(self.sampler.calls)


if __name__ == '__main__':
    unittest.main()
