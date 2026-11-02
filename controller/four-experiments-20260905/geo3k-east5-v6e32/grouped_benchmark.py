"""Opt-in control for a gated grouped-decode benchmark; never promotes itself.

Original eight-row calls and grouped candidates receive the same four requests,
scalar seeds, 2048-token limit, and unchanged KV flag/parameter object. Returned
selection is only a proposal, after an immutable local report was persisted and
validated. Injected clocks/runners support CPU control tests, not TPU speed claims.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import tempfile
import time

import numpy as np

SCHEMA = 1
REPEATS = 3
LOGPROB_ATOL = 1e-6
MIN_TIME_REDUCTION = 0.05
PROVENANCE_SCHEMA = 1
MAX_RECEIPT_BYTES = 65536
MAX_SOURCE_BYTES = 4 * 1024 * 1024
MAX_TOKEN_IDS = 256


class BenchmarkInvariantError(RuntimeError):
    pass


class ReportValidationError(RuntimeError):
    pass


def _kv_flag():
    import kv_update
    return kv_update.FAST_PATH


def _number(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(name + ' must be a finite number')
    if value < 0 or (positive and value <= 0):
        raise ValueError(name + ' is outside the allowed range')
    return float(value)


def _requests(requests):
    if len(requests) != 4:
        raise ValueError('Benchmark requires exactly four original eight-row requests')
    result = []
    for request in requests:
        value = dict(request)
        if isinstance(value.get('prompts'), str) or len(value.get('prompts', ())) != 8:
            raise ValueError('Every request must contain exactly eight original prompts')
        if not all(isinstance(prompt, str) for prompt in value['prompts']):
            raise ValueError('Prompts must be strings')
        if type(value.get('seed')) is not int or value.get('row_seeds') is not None:
            raise ValueError('Keep each original scalar group seed; row_seeds are forbidden')
        if value.get('max_new_tokens') != 2048 or value.get('forced_prompt_length') != 1024:
            raise ValueError('Benchmark requires the full 1024+2048 production sequence')
        if value.get('return_logprobs') is not True:
            raise ValueError('Full sampled logprobs are required')
        if value.get('images') is not None and len(value['images']) != 8:
            raise ValueError('Image rows must match the original eight-row request')
        # Do not clone/reprocess PIL pixels or change any request values.
        result.append(value)
    return tuple(result)


def _read_bounded(path, limit):
    """Read one exact local file; no directory discovery or network clients."""
    with Path(path).open('rb') as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError('Local provenance file exceeds its bounded read limit')
    return data


def _scalar_control(value):
    if value is None:
        return None
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)):
        result = value.item() if isinstance(value, np.generic) else value
        if math.isfinite(result):
            return result
    return {'unavailable': 'not a finite numeric scalar'}


def _token_ids(values):
    if values is None:
        return None
    if not isinstance(values, (list, tuple, np.ndarray)) or (isinstance(values, np.ndarray) and values.ndim != 1):
        return {'unavailable': 'not a token-id sequence'}
    if len(values) > MAX_TOKEN_IDS:
        return {'unavailable': 'token-id list exceeds bounded provenance limit', 'count': len(values)}
    if any(not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) for value in values):
        return {'unavailable': 'token IDs are not integers'}
    return [int(value) for value in values]


def _sampling_provenance(request, sampler):
    temperature = _scalar_control(request.get('temperature', 1.0))
    top_p = _scalar_control(request.get('top_p'))
    top_k = _scalar_control(request.get('top_k'))
    eos = _token_ids(request.get('eos_tokens'))
    eos_source = 'request'
    if eos is None or eos == []:
        default = getattr(getattr(sampler, '_tokenizer', None), 'eos_token_id', None)
        eos = _token_ids([default]) if default is not None else None
        eos_source = 'sampler_default' if eos is not None else 'unavailable_default'
    result = {'temperature': temperature, 'top_p': top_p, 'top_k': top_k,
              'eos_tokens': eos, 'eos_source': eos_source,
              'forbidden_tokens': _token_ids(request.get('forbidden_tokens')),
              'return_logprobs': request.get('return_logprobs') is True}
    # Record the pinned sampler's effective mode without changing the request.
    if (temperature is not None and not isinstance(temperature, dict)
            and not isinstance(top_p, dict) and not isinstance(top_k, dict)):
        normalized_k = None if top_k is not None and top_k <= 0 else top_k
        greedy = temperature == 0.0 or (top_p is None and normalized_k is None)
        result['effective_mode'] = 'greedy' if greedy else 'top_p'
        result['effective_top_p'] = 1.0 if greedy or top_p is None else top_p
        result['effective_top_k'] = None if greedy else normalized_k
    return result


def _checkpoint_provenance():
    explicit = os.environ.get('GEO3K_RECOVERY_RECEIPT_FILE')
    token = os.environ.get('GEO3K_DEPLOYMENT_TOKEN', '')
    shared = os.environ.get('GEO3K_SHARED')
    if explicit:
        path = Path(explicit)
    elif shared and re.fullmatch('[0-9a-f]{32}', token):
        path = Path(shared) / ('fleet-restored-' + token + '.json')
    else:
        return {'status': 'unavailable', 'reason': 'missing local restore context'}
    if path.suffix != '.json':
        return {'status': 'unavailable', 'reason': 'receipt path is not a JSON receipt'}
    try:
        receipt = json.loads(_read_bounded(path, MAX_RECEIPT_BYTES))
        if (not isinstance(receipt, dict) or type(receipt.get('step')) is not int
                or receipt['step'] < 1 or type(receipt.get('rollout_step')) is not int
                or receipt['rollout_step'] < 0 or type(receipt.get('bytes')) is not int
                or receipt['bytes'] <= 0
                or re.fullmatch('[0-9a-f]{64}', str(receipt.get('sha256', ''))) is None):
            return {'status': 'unavailable', 'reason': 'invalid full-state receipt identity'}
        # Explicit allowlist: never persist arbitrary receipt fields or auth data.
        identity = {name: receipt[name] for name in ('step', 'rollout_step', 'bytes', 'sha256')}
        for name in ('transport', 'repo_id', 'revision', 'filename', 'bucket', 'object', 'generation', 'region'):
            value = receipt.get(name)
            if isinstance(value, str) and len(value) <= 2048:
                identity[name] = value
        committed = receipt.get('checkpoint_commit_timestamp_nsecs')
        if type(committed) is int:
            identity['checkpoint_commit_timestamp_nsecs'] = committed
        canonical = json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()
        result = {'status': 'available', 'file': path.name,
                  'identity': identity, 'identity_sha256': hashlib.sha256(canonical).hexdigest(),
                  'recovery_counters_match': None}
        expected_step = os.environ.get('GEO3K_RECOVERY_STEP')
        expected_rollout = os.environ.get('GEO3K_RECOVERY_ROLLOUT_STEP')
        if expected_step is not None and expected_rollout is not None:
            try:
                expected = {'step': int(expected_step), 'rollout_step': int(expected_rollout)}
            except ValueError:
                result.update(status='counter_mismatch', recovery_counters_match=False,
                              reason='invalid recovery counters in environment')
            else:
                matches = identity['step'] == expected['step'] and identity['rollout_step'] == expected['rollout_step']
                result.update(recovery_counters_match=matches, expected_recovery_counters=expected)
                if not matches:
                    result['status'] = 'counter_mismatch'
        return result
    except (OSError, ValueError, TypeError) as error:
        # Exception text may contain receipt contents; retain only its type.
        return {'status': 'unavailable', 'reason': type(error).__name__}


def _module_path(name):
    module = sys.modules.get(name)
    filename = getattr(module, '__file__', None)
    return Path(filename) if isinstance(filename, str) else None


def _source_provenance():
    entry = Path(__file__).resolve().parent
    paths = {'grouped_benchmark': (Path(__file__), 'executing_module')}
    for name in ('grouped_decode', 'grouped_sampler', 'grouped_state', 'sampler_phases',
                 'grouped_tuning', 'kv_update', 'kv_tuning'):
        loaded = _module_path(name)
        paths[name] = (loaded or entry / (name + '.py'), 'loaded_module' if loaded else 'entry_file')
    for label, module_name in (('sampler', 'qwen3vl.sampler'),
                               ('loaded_model', 'qwen3vl.model'),
                               ('runtime', 'qwen3vl.grpo.runtime'),
                               ('rollout', 'qwen3vl.rollout.qwen3vl_vanilla_rollout')):
        paths[label] = (_module_path(module_name), 'loaded_module')
    runtime_path = paths['runtime'][0]
    if runtime_path is not None:
        paths['source_model'] = (runtime_path.resolve().parents[1] / 'model.py', 'immutable_source_path')
    result = {}
    for name, (path, origin) in paths.items():
        if path is None:
            result[name] = {'status': 'unavailable', 'reason': 'module not loaded'}
            continue
        try:
            contents = _read_bounded(path, MAX_SOURCE_BYTES)
            result[name] = {'status': 'available', 'origin': origin, 'file': path.name,
                            'sha256': hashlib.sha256(contents).hexdigest(), 'bytes': len(contents)}
        except (OSError, ValueError) as error:
            result[name] = {'status': 'unavailable', 'reason': type(error).__name__}
    return result


def _provenance():
    # Optional metadata must not change benchmark gates. Missing files are
    # explicit, and receipt identity never claims an unperformed cloud readback.
    return {'schema': PROVENANCE_SCHEMA, 'checkpoint': _checkpoint_provenance(),
            'source_hashes': _source_provenance()}


def _manifest(requests, sampler=None):
    result = []
    for request in requests:
        digest = hashlib.sha256(json.dumps(request['prompts'], ensure_ascii=False).encode()).hexdigest()
        result.append({'rows': 8, 'seed': request['seed'], 'prompts_sha256': digest,
                       'max_new_tokens': 2048, 'forced_prompt_length': 1024,
                       'has_images': request.get('images') is not None,
                       'sampling': _sampling_provenance(request, sampler),
                       'vision_padding': [request.get(name) for name in
                           ('forced_vision_length', 'forced_vision_windows', 'forced_vision_hw')]})
    return result


def _materialize(outputs):
    """Include any pending host transfer in the measured end-to-end interval."""
    result = []
    for output in outputs:
        item = dict(output)
        for name in ('prompt_tokens', 'token_buffer', 'token_valid_mask'):
            if name in item and item[name] is not None:
                item[name] = np.asarray(item[name])
        for name in ('completion_tokens', 'completion_logprobs'):
            if name in item and item[name] is not None:
                item[name] = [np.asarray(row) for row in item[name]]
        result.append(item)
    return result


def _check_outputs(outputs):
    if len(outputs) != 4:
        raise ValueError('Output must contain four original groups in original order')
    required = ('texts', 'prompt_tokens', 'completion_tokens', 'completion_terminated',
                'completion_logprobs', 'prompt_seq_len')
    for group, output in enumerate(outputs):
        if any(name not in output for name in required):
            raise ValueError(f'Group {group} is missing required sampler output')
        prompts = np.asarray(output['prompt_tokens'])
        if prompts.shape != (8, 1024) or not np.issubdtype(prompts.dtype, np.integer):
            raise ValueError('Prompt tokens must be integer [8,1024]')
        if output['prompt_seq_len'] != 1024:
            raise ValueError('Sampler changed the original prompt width')
        for name in ('texts', 'completion_tokens', 'completion_terminated', 'completion_logprobs'):
            if output[name] is None or len(output[name]) != 8:
                raise ValueError(name + ' must contain exactly eight rows')
        if not all(isinstance(text, str) for text in output['texts']):
            raise ValueError('Output text must contain strings')
        if not all(isinstance(value, (bool, np.bool_)) for value in output['completion_terminated']):
            raise ValueError('Termination metadata must contain booleans')
        for tokens, logprobs in zip(output['completion_tokens'], output['completion_logprobs']):
            tokens, logprobs = np.asarray(tokens), np.asarray(logprobs)
            if tokens.ndim != 1 or len(tokens) > 2048 or not np.issubdtype(tokens.dtype, np.integer):
                raise ValueError('Completion tokens must be integer vectors of at most2048 tokens')
            if logprobs.shape != tokens.shape or not np.issubdtype(logprobs.dtype, np.floating) or not np.isfinite(logprobs).all():
                raise ValueError('Sampled logprobs must be finite and aligned with every completion token')
        if output.get('token_buffer') is not None:
            buffer = np.asarray(output['token_buffer'])
            if buffer.shape != (8, 3072) or not np.issubdtype(buffer.dtype, np.integer):
                raise ValueError('Full token buffer must be integer [8,3072]')
            if not np.array_equal(buffer[:, :1024], prompts):
                raise ValueError('Full token buffer disagrees with returned prompt tokens')
            for row, tokens in enumerate(output['completion_tokens']):
                if not np.array_equal(buffer[row, 1024:1024 + len(tokens)], tokens):
                    raise ValueError('Full token buffer disagrees with returned completion tokens')
        if output.get('token_valid_mask') is not None:
            mask = np.asarray(output['token_valid_mask'])
            if mask.shape != (8, 3072) or mask.dtype != np.bool_:
                raise ValueError('Full token validity mask must be boolean [8,3072]')


def compare_outputs(reference, candidate):
    """Exact logical outputs and optional complete buffers; tight finite logps."""
    result = {'passed': False, 'max_abs_logprob_error': None, 'logprob_atol': LOGPROB_ATOL,
              'full_token_buffer_checked': False, 'full_valid_mask_checked': False}
    try:
        _check_outputs(reference)
        _check_outputs(candidate)
        worst = 0.0
        for original, proposed in zip(reference, candidate):
            for name in ('texts', 'completion_terminated'):
                if list(original[name]) != list(proposed[name]):
                    raise ValueError(name + ' differs')
            if original['prompt_seq_len'] != proposed['prompt_seq_len']:
                raise ValueError('prompt_seq_len differs')
            if not np.array_equal(original['prompt_tokens'], proposed['prompt_tokens']):
                raise ValueError('prompt_tokens differs')
            for first, second in zip(original['completion_tokens'], proposed['completion_tokens']):
                if not np.array_equal(first, second):
                    raise ValueError('completion_tokens differs')
            for name, checked in (('token_buffer', 'full_token_buffer_checked'),
                                  ('token_valid_mask', 'full_valid_mask_checked')):
                available = original.get(name) is not None
                if available != (proposed.get(name) is not None):
                    raise ValueError(name + ' availability differs')
                if available:
                    if not np.array_equal(original[name], proposed[name]):
                        raise ValueError(name + ' differs')
                    result[checked] = True
            for first, second in zip(original['completion_logprobs'], proposed['completion_logprobs']):
                a, b = np.asarray(first, np.float64), np.asarray(second, np.float64)
                worst = max(worst, float(np.max(np.abs(a - b))) if a.size else 0.0)
        result['max_abs_logprob_error'] = worst
        result['passed'] = worst <= LOGPROB_ATOL
        if not result['passed']:
            result['reason'] = 'sampled logprob error exceeds tolerance'
    except (ValueError, TypeError, KeyError) as error:
        result['reason'] = str(error)
    return result


def _phase_timings(value, groups):
    prefill = list(value['prefill_seconds'])
    if len(prefill) != groups:
        raise ValueError('Runner phase timings must include every original prefill')
    result = {'prefill_seconds': [_number(float(item), 'prefill_seconds') for item in prefill]}
    for name in ('packing_seconds', 'decode_seconds', 'finalize_seconds', 'total_seconds'):
        result[name] = _number(float(value[name]), name)
    subtotal = sum(result['prefill_seconds']) + sum(result[name] for name in
                    ('packing_seconds', 'decode_seconds', 'finalize_seconds'))
    if result['total_seconds'] + 1e-4 < subtotal:
        raise ValueError('Runner phase durations exceed its total duration')
    return result


def _eligible(variant, baseline_seconds):
    measured = variant.get('measurements', [])
    if variant.get('failure') or len(measured) != REPEATS:
        return False
    runs = [variant.get('warmup', {}), *measured]
    if any(not run.get('parity', {}).get('passed') for run in runs):
        return False
    median = statistics.median(_number(run['seconds'], 'measured seconds', positive=True) for run in measured)
    return median < baseline_seconds * (1.0 - MIN_TIME_REDUCTION)


def validate_report(report):
    """Recompute proposal gates from the persisted timings/parity evidence."""
    try:
        if report['schema'] != SCHEMA or report['promotion_performed'] is not False:
            raise ValueError('Unsupported report schema or automatic promotion claim')
        if report['repeats'] != REPEATS or report['logprob_atol'] != LOGPROB_ATOL:
            raise ValueError('Benchmark gates were weakened')
        if report['min_time_reduction'] != MIN_TIME_REDUCTION or len(report['requests']) != 4:
            raise ValueError('Benchmark shape or speed gate differs')
        if type(report['kv_fast_path']) is not bool:
            raise ValueError('Missing exact KV flag setting')
        if report['status'] not in ('completed', 'candidate_failed', 'baseline_failed', 'invariant_changed'):
            raise ValueError('Unknown benchmark status')
        if report['status'] in ('baseline_failed', 'invariant_changed') and report['safe_to_continue']:
            raise ValueError('Unsafe failure was marked safe')
        baseline = report['variants'][0]
        if baseline['decode_batch_size'] != 8:
            raise ValueError('Original baseline8 must be first')
        expected = 8
        for request in report['requests']:
            if (request['rows'] != 8 or type(request['seed']) is not int
                    or request['max_new_tokens'] != 2048 or request['forced_prompt_length'] != 1024):
                raise ValueError('Persisted requests changed the production shape/seed contract')
        for variant in report['variants']:
            for run in ([variant['warmup']] if 'warmup' in variant else []) + variant.get('measurements', []):
                _number(run['seconds'], 'run seconds', positive=True)
                parity = run['parity']
                if type(parity['passed']) is not bool or parity['logprob_atol'] != LOGPROB_ATOL:
                    raise ValueError('Invalid persisted parity gate')
                if parity['passed'] and _number(parity['max_abs_logprob_error'], 'logprob error') > LOGPROB_ATOL:
                    raise ValueError('Persisted parity error exceeds its gate')
            if 'median_seconds' in variant and len(variant.get('measurements', [])) == REPEATS:
                if variant['median_seconds'] != statistics.median(item['seconds'] for item in variant['measurements']):
                    raise ValueError('Persisted median differs from measured repetitions')
        if report['status'] == 'completed':
            if [variant['decode_batch_size'] for variant in report['variants']] != [8, 16, 32]:
                raise ValueError('Completed benchmark must include baseline8, candidate16 and candidate32')
            if not report['safe_to_continue'] or len(baseline.get('measurements', [])) != REPEATS:
                raise ValueError('Completed benchmark lacks a valid baseline')
            runs = [baseline.get('warmup', {}), *baseline['measurements']]
            if any(not run.get('parity', {}).get('passed') for run in runs):
                raise ValueError('Baseline failed its own exact-output checks')
            baseline_seconds = statistics.median(_number(run['seconds'], 'baseline seconds', positive=True)
                                                  for run in baseline['measurements'])
            eligible = [variant for variant in report['variants'][1:] if _eligible(variant, baseline_seconds)]
            if eligible:
                expected = min(eligible, key=lambda variant: statistics.median(
                    item['seconds'] for item in variant['measurements']))['decode_batch_size']
        if expected not in (8, 16, 32) or report['proposed_decode_batch_size'] != expected:
            raise ValueError('Proposed batch does not follow persisted correctness/speed gates')
        # Also reject any JSON nonfinite number, including phase diagnostics.
        json.dumps(report, allow_nan=False)
    except (KeyError, TypeError, ValueError, IndexError) as error:
        raise ReportValidationError(str(error)) from error
    return report


def load_report(path):
    return validate_report(json.loads(Path(path).read_text()))


def _persist_report(report, path):
    """Atomically publish once; never replace an existing experiment report."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    validate_report(report)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name + '-', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w') as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)  # Atomic create-if-absent; fails on an existing path.
        directory = os.open(path.parent, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        os.unlink(temporary)
    return load_report(path)


def run_benchmark(sampler, requests, report_path, *, runner=None, clock=time.perf_counter,
                  kv_flag_getter=None):
    """Return a validated persisted proposal; never install/enable an optimization.

    A caller must treat safe_to_continue=False as fatal, especially if the
    parameter object or KV flag changed. Candidate exceptions with unchanged
    invariants stop larger experiments and keep baseline8. Report I/O failures
    raise; no unpersisted proposal is returned.
    """
    requests = _requests(requests)
    path = Path(report_path).resolve()
    if path.exists():
        raise FileExistsError('Benchmark report already exists: ' + str(path))
    flag = _kv_flag if kv_flag_getter is None else kv_flag_getter
    initial_flag = flag()
    if type(initial_flag) is not bool:
        raise BenchmarkInvariantError('KV flag must be an explicit boolean')
    params = sampler._flattened_model_state
    if runner is None:
        from grouped_sampler import GroupedSamplerRunner
        runner = GroupedSamplerRunner(sampler)
    if getattr(runner, 'sampler', None) is not sampler:
        raise BenchmarkInvariantError('Grouped runner must use the exact original sampler object')

    def guard():
        if sampler._flattened_model_state is not params or flag() is not initial_flag:
            raise BenchmarkInvariantError('Rollout parameters or KV fast-path flag changed during benchmark')

    report = {'schema': SCHEMA, 'status': 'completed', 'safe_to_continue': True,
              'promotion_performed': False, 'proposed_decode_batch_size': 8,
              'kv_fast_path': initial_flag, 'repeats': REPEATS, 'logprob_atol': LOGPROB_ATOL,
              'min_time_reduction': MIN_TIME_REDUCTION, 'requests': _manifest(requests, sampler),
              'provenance': _provenance(),
              'report_path': str(path), 'variants': [],
              'timing_scope': 'same32rows end-to-end; warmup separate; candidate phases include encoding in prefill',
              'clock_injected': clock is not time.perf_counter,
              'limitations': ['CPU control tests with injected clocks are not TPU performance evidence',
                              'Baseline original API exposes no prefill/decode/finalize phase timings',
                              'Warmup duration includes compile plus execution, not isolated compiler time',
                              'No optimization is installed or promoted by this benchmark']}

    def execute(size):
        guard()
        began = clock()
        outputs, calls = [], []
        width = size // 8
        for start in range(0, 4, width):
            guard()
            tick = clock()
            subset = [dict(request) for request in requests[start:start + width]]
            if size == 8:
                output = sampler.generate_with_tokens(**subset[0])
                values = _materialize([output])
                phases = {'prefill_seconds': None, 'packing_seconds': None,
                          'decode_seconds': None, 'finalize_seconds': None,
                          'unavailable_reason': 'original API exposes only end-to-end duration'}
            else:
                generated, timing = runner.generate_groups(subset)
                values = _materialize(generated)
                if len(values) != width:
                    raise ValueError('Runner changed original group count')
                phases = _phase_timings(timing, width)
            guard()
            duration = _number(float(clock() - tick), 'call duration', positive=True)
            calls.append({'groups': width, 'wall_seconds': duration, 'phases': phases})
            outputs.extend(values)
        seconds = _number(float(clock() - began), 'variant duration', positive=True)
        return outputs, {'seconds': seconds, 'calls': calls}

    reference = None
    for size in (8, 16, 32):
        variant = {'decode_batch_size': size, 'prefill_batch_size': 8, 'measurements': []}
        report['variants'].append(variant)
        try:
            outputs, warmup = execute(size)
            if size == 8:
                _check_outputs(outputs)
                reference = outputs
            warmup['parity'] = compare_outputs(reference, outputs)
            variant['warmup'] = warmup
            for _ in range(REPEATS):
                outputs, measured = execute(size)
                measured['parity'] = compare_outputs(reference, outputs)
                variant['measurements'].append(measured)
            variant['median_seconds'] = statistics.median(item['seconds'] for item in variant['measurements'])
            if size == 8 and not all(item['parity']['passed'] for item in [warmup, *variant['measurements']]):
                raise ValueError('Original baseline outputs are invalid or nondeterministic')
        except Exception as error:
            invariant = isinstance(error, BenchmarkInvariantError)
            try:
                guard()
            except BenchmarkInvariantError:
                invariant = True
            variant['failure'] = {'type': type(error).__name__, 'message': str(error)[:700]}
            report['status'] = ('invariant_changed' if invariant else
                                'baseline_failed' if size == 8 else 'candidate_failed')
            report['safe_to_continue'] = not invariant and size != 8
            break
    if report['status'] == 'completed':
        baseline = report['variants'][0]['median_seconds']
        eligible = [variant for variant in report['variants'][1:] if _eligible(variant, baseline)]
        for variant in report['variants']:
            variant['time_reduction_percent'] = 100.0 * (1.0 - variant['median_seconds'] / baseline)
        if eligible:
            report['proposed_decode_batch_size'] = min(eligible, key=lambda item: item['median_seconds'])['decode_batch_size']
    # Report creation/readback must succeed before the caller sees a proposal.
    guard_failed = False
    try:
        guard()
    except BenchmarkInvariantError:
        guard_failed = True
    if guard_failed:
        report.update(status='invariant_changed', safe_to_continue=False, proposed_decode_batch_size=8)
    return _persist_report(report, path)
