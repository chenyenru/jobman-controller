"""Gate KV promotion on complete, production-seeded rollout chunks.

This runs once after restore in the training process, before its normal rollout.
The benchmark never changes the production config, optimizer, or data iterator.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

import jax
import numpy as np
import kv_update
from qwen3vl.grpo import runtime


PARITY_ATOL = 1e-6
REPEATS = 3


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _identity():
    """Read exact local provenance; never discover checkpoints by listing."""
    shared = Path(os.environ['GEO3K_SHARED'])
    explicit = os.environ.get('GEO3K_RECOVERY_RECEIPT_FILE')
    receipt_path = (Path(explicit) if explicit else shared /
                    ('fleet-restored-' + os.environ['GEO3K_DEPLOYMENT_TOKEN'] + '.json'))
    receipt = json.loads(receipt_path.read_text())
    step = int(os.environ['GEO3K_RECOVERY_STEP'])
    rollout_step = int(os.environ['GEO3K_RECOVERY_ROLLOUT_STEP'])
    if (type(receipt.get('step')) is not int or receipt['step'] != step
            or type(receipt.get('rollout_step')) is not int
            or receipt['rollout_step'] != rollout_step
            or re.fullmatch('[0-9a-f]{64}', str(receipt.get('sha256', ''))) is None):
        raise ValueError('Benchmark receipt does not match restored full state')
    # runtime is loaded from the immutable source, even when model uses an overlay.
    source_model = Path(runtime.__file__).resolve().parents[1] / 'model.py'
    result = {
        'source_model_sha256': _digest(source_model),
        'source_runtime_sha256': _digest(runtime.__file__),
        'kv_helper_sha256': _digest(kv_update.__file__),
        'benchmark_sha256': _digest(__file__),
        'checkpoint': {key: receipt[key] for key in (
            'step', 'rollout_step', 'sha256', 'bytes', 'transport', 'repo_id',
            'revision', 'filename', 'bucket', 'object', 'generation', 'region',
            'checkpoint_commit_timestamp_nsecs') if key in receipt},
        'checkpoint_receipt_file': str(receipt_path),
    }
    model = sys.modules.get('qwen3vl.model')
    if model is not None and getattr(model, '__file__', None):
        result['loaded_model_sha256'] = _digest(model.__file__)
    return result


def _compare(reference, candidate):
    """Compare each complete chunk, including every generated token."""
    if len(reference) != len(candidate):
        return {'passed': False, 'reason': 'chunk count differs'}
    worst = 0.0
    rows = 0
    tokens = 0
    for old, new in zip(reference, candidate):
        for key in ('tokens', 'left_padded_prompt_tokens', 'terminated', 'text'):
            a, b = getattr(old, key, None), getattr(new, key, None)
            if a is None or b is None or len(a) != len(b):
                return {'passed': False, 'reason': key + ' missing or row count differs'}
            if any(not np.array_equal(x, y) for x, y in zip(a, b)):
                return {'passed': False, 'reason': key + ' differs'}
        if old.prompt_seq_len != new.prompt_seq_len:
            return {'passed': False, 'reason': 'prompt_seq_len differs'}
        expected_rows = len(old.tokens)
        for output in (old, new):
            if any(len(getattr(output, key)) != expected_rows for key in
                   ('left_padded_prompt_tokens', 'terminated', 'text')):
                return {'passed': False, 'reason': 'inconsistent output row counts'}
        a, b = old.logprobs, new.logprobs
        if a is None or b is None or len(a) != expected_rows or len(b) != expected_rows:
            return {'passed': False, 'reason': 'logprob row count differs or missing'}
        for old_tokens, x, y in zip(old.tokens, a, b):
            x, y = np.asarray(x), np.asarray(y)
            if (x.shape != y.shape or x.shape != np.asarray(old_tokens).shape
                    or not np.isfinite(x).all() or not np.isfinite(y).all()):
                return {'passed': False, 'reason': 'invalid logprob shape/values'}
            worst = max(worst, float(np.max(np.abs(x - y))) if x.size else 0.0)
            tokens += x.size
        rows += expected_rows
    return {'passed': worst <= PARITY_ATOL, 'max_abs_logprob_error': worst,
            'atol': PARITY_ATOL, 'completion_rows': rows, 'generated_tokens': tokens}


def _chunks(rollout, prompts, images, config, num_splits):
    if jax.process_count() != 1:
        raise ValueError('KV benchmark supports the single-host v6e-8 only')
    if num_splits < 1 or len(prompts) % num_splits:
        raise ValueError('Production prompt batch is not divisible by num_splits')
    chunk_size = len(prompts) // num_splits
    if chunk_size != 8 or len(images) != len(prompts):
        raise ValueError('KV benchmark requires complete eight-row production chunks')
    if config.max_tokens_to_generate != 2048 or not config.return_logprobs:
        raise ValueError('KV benchmark requires production 2048-token logprob generation')
    indices = sorted({0, num_splits // 2, num_splits - 1})
    chunks = []
    for index in indices:
        lo, hi = index * chunk_size, (index + 1) * chunk_size
        pictures = images[lo:hi]
        caps = rollout.vision_hard_caps
        target = None
        if caps is not None and pictures:
            shape = rollout.measure_vision_shape(pictures)
            # The production resolver reduces across hosts per chunk, never
            # across chunks. On one host this is the exact production target.
            target = runtime.resolve_actor_vision_padding_targets(
                np.asarray([[shape]], dtype=np.int32),
                max_patches=caps[0], max_windows=caps[1], max_hw=caps[2],
            )[0]
        seed = config.seed if num_splits == 1 else config.seed * 1000 + index
        chunks.append({'index': index, 'range': [lo, hi], 'seed': seed,
                       'vision_target': target, 'prompts': prompts[lo:hi],
                       'images': pictures})
    return chunks


def _run_chunks(rollout, chunks, config):
    outputs = []
    elapsed = 0.0
    for chunk in chunks:
        # Isolate even unexpected config mutation by generate() from other calls.
        call_config = copy.deepcopy(config)
        call_config.seed = chunk['seed']
        if chunk['vision_target'] is not None:
            rollout.set_vision_padding_target(chunk['vision_target'])
        begin = time.perf_counter()
        output = rollout.generate(prompts=chunk['prompts'], images=chunk['images'],
                                  rollout_config=call_config)
        # generate() materializes tokens and logps on the host before returning.
        elapsed += time.perf_counter() - begin
        if len(output.tokens) != len(chunk['prompts']):
            raise ValueError('Benchmark output does not cover the complete production chunk')
        if any(len(tokens) > call_config.max_tokens_to_generate for tokens in output.tokens):
            raise ValueError('Benchmark output exceeds the production generation limit')
        outputs.append(output)
    if not np.isfinite(elapsed) or elapsed <= 0:
        raise ValueError('Invalid benchmark elapsed time')
    return outputs, elapsed


def _benchmark(rollout, prompts, images, config, num_splits, step):
    report = {'schema': 2, 'selected_fast_path': False, 'rollout_step': step,
              'max_new_tokens': config.max_tokens_to_generate,
              'scope': 'complete production chunks; optimizer validation is separate',
              'identity': _identity(), 'rows': []}
    chunks = _chunks(rollout, prompts, images, config, num_splits)
    report['chunks'] = [{key: value for key, value in chunk.items()
                         if key not in {'prompts', 'images'}} for chunk in chunks]
    reference = None
    print('GEO3K_KV_BENCHMARK_START', flush=True)
    for fast in (False, True):
        kv_update.FAST_PATH = fast
        jax.clear_caches()
        _run_chunks(rollout, chunks, config)  # Warm every selected production shape.
        timings = []
        checks = []
        for _ in range(REPEATS):
            output, seconds = _run_chunks(rollout, chunks, config)
            if reference is None:
                reference = output
            # Check every measured repetition, not just the last repetition.
            checks.append(_compare(reference, output))
            timings.append(seconds)
        errors = [check.get('max_abs_logprob_error') for check in checks]
        row = {'fast_path': fast, 'seconds': float(np.median(timings)),
               'timings': timings, 'parity': {
                   'passed': all(check['passed'] for check in checks),
                   'max_abs_logprob_error': (max(errors) if all(error is not None for error in errors) else None),
                   'atol': PARITY_ATOL,
                   'repetitions': checks}, 'max_new_tokens': config.max_tokens_to_generate}
        report['rows'].append(row)
        print('GEO3K_KV_BENCHMARK=' + json.dumps(row), flush=True)
    baseline, candidate = report['rows']
    report['selected_fast_path'] = (baseline['parity']['passed']
                                   and candidate['parity']['passed']
                                   and candidate['seconds'] < baseline['seconds'] * 0.95)
    report['time_reduction_percent'] = 100 * (1 - candidate['seconds'] / baseline['seconds'])
    return report


def install():
    original = runtime.generate_in_chunks
    done = False
    report_path = Path(os.environ['GEO3K_SHARED']) / 'kv-cache-profile.json'

    def wrapped(rollout, prompt_texts, images, rollout_config, num_splits, step,
                host_config=None, progress_callback=None):
        nonlocal done
        if not done:
            saved_target = rollout._active_vision_padding_target
            chosen = False
            report = None
            try:
                report = _benchmark(rollout, prompt_texts, images, rollout_config,
                                    num_splits, step)
                chosen = report['selected_fast_path']
                # Persist proof before enabling the candidate for production.
                temporary = report_path.with_suffix('.tmp')
                temporary.write_text(json.dumps(report, indent=2))
                temporary.replace(report_path)
            except Exception as error:
                chosen = False
                report = {'schema': 2, 'selected_fast_path': False,
                          'rollout_step': step, 'error': type(error).__name__ + ': ' + str(error),
                          'scope': 'benchmark failed; production uses baseline'}
                print('GEO3K_KV_BENCHMARK_FAILED=' + json.dumps(report), flush=True)
                try:
                    report_path.write_text(json.dumps(report, indent=2))
                except OSError as write_error:
                    print('GEO3K_KV_REPORT_FAILED=' + type(write_error).__name__, flush=True)
            finally:
                # Interrupts also restore the baseline and clear traced globals.
                # On normal success the candidate's just-validated cache remains.
                try:
                    rollout.set_vision_padding_target(saved_target)
                finally:
                    if sys.exc_info()[0] is not None:
                        chosen = False
                    kv_update.FAST_PATH = chosen
                    if not chosen:
                        jax.clear_caches()
            done = True
            print('GEO3K_KV_SELECTED=' + json.dumps(report), flush=True)
            try:
                import wandb
                if wandb.run is not None:
                    wandb.config.update({'profile_kv_fast_path': chosen,
                                         'profile_kv_report': report}, allow_val_change=True)
            except Exception as error:
                # Optional telemetry must not interrupt otherwise valid training.
                print('GEO3K_KV_WANDB_FAILED=' + type(error).__name__, flush=True)
        return original(
            rollout, prompt_texts, images, rollout_config, num_splits, step,
            host_config, **({'progress_callback': progress_callback}
                            if progress_callback is not None else {}))

    runtime.generate_in_chunks = wrapped
