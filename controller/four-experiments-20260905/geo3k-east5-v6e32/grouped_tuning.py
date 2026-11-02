"""Opt-in, in-process production gate for prefill-eight/grouped decoding.

Install BEFORE kv_tuning.install(): the outer KV gate then completes before
this wrapper benchmarks grouped decoding under that same selected KV flag.
Nothing is installed unless GEO3K_BENCHMARK_GROUPED=1. Benchmark fallback is
allowed only before production starts; a production failure is never replayed.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import time

import jax
import numpy as np
import kv_update
from qwen3vl.grpo import runtime


SOURCE_RUNTIME_SHA256 = '21c50416533be3236839c2100f7ed288a41ef482e72b7e722ace990b2f7604ee'
SOURCE_ROLLOUT_SHA256 = 'b1da226143fcf9fb795db26bb5004da6c988197addaa00cd4577d250e16d32ef'


def _assert_pinned_sources():
    runtime_path = Path(runtime.__file__).resolve()
    rollout_path = runtime_path.parents[1] / 'rollout/qwen3vl_vanilla_rollout.py'
    for path, expected in ((runtime_path, SOURCE_RUNTIME_SHA256),
                           (rollout_path, SOURCE_ROLLOUT_SHA256)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Grouped request/aggregation source SHA256 changed: ' + path.name)


def _unsupported(rollout, prompts, images, config, splits):
    if (os.environ.get('GEO3K_TOPOLOGY') != 'v6e-8' or jax.process_count() != 1
            or jax.local_device_count() != 8 or jax.device_count() != 8):
        return 'requires one host with eight v6e devices'
    if (type(splits) is not int or splits < 4 or len(prompts) != splits * 8
            or images is None or len(images) != len(prompts)):
        return 'requires at least four complete original eight-row image chunks'
    if (config.max_tokens_to_generate != 2048 or config.max_prompt_length != 1024
            or not config.return_logprobs):
        return 'requires production 1024-prompt/2048-generation logprob configuration'
    if (not callable(getattr(rollout, 'effective_seed', None))
            or not callable(getattr(rollout, 'measure_vision_shape', None))
            or not callable(getattr(rollout, 'set_vision_padding_target', None))
            or getattr(rollout, 'vision_hard_caps', None) is None
            or getattr(rollout, '_sampler', None) is None):
        return 'requires the pinned vanilla multimodal rollout interface'
    return None


def _requests(rollout, prompts, images, config, splits):
    """Match pinned runtime chunking and Qwen3VLVanillaRollout.generate kwargs."""
    shapes = []
    shape_cache = {}
    for index in range(splits):
        pictures = images[index * 8:(index + 1) * 8]
        key = tuple(id(image) for image in pictures)
        if key not in shape_cache:
            shape_cache[key] = rollout.measure_vision_shape(pictures)
        shapes.append(shape_cache[key])
    caps = rollout.vision_hard_caps
    # On one host, the production gather is this exact leading singleton axis.
    targets = runtime.resolve_actor_vision_padding_targets(
        np.asarray(shapes, dtype=np.int32)[None, ...],
        max_patches=caps[0], max_windows=caps[1], max_hw=caps[2])
    top_p, top_k = config.top_p, config.top_k
    if top_k is not None and top_k <= 0:
        top_k = None
    if config.temperature == 0.0:
        top_p, top_k = None, None
    result = []
    for index, target in enumerate(targets):
        lo, hi = index * 8, (index + 1) * 8
        seed = rollout.effective_seed(config.seed * 1000 + index)
        if type(seed) is not int:
            raise ValueError('Pinned rollout effective_seed did not return a scalar integer')
        result.append(dict(prompts=prompts[lo:hi], images=list(images[lo:hi]),
            max_new_tokens=config.max_tokens_to_generate, temperature=config.temperature,
            top_p=top_p, top_k=top_k, eos_tokens=config.eos_tokens, seed=seed,
            row_seeds=None, return_logprobs=config.return_logprobs,
            forced_prompt_length=config.max_prompt_length,
            forced_vision_length=int(target[0]), forced_vision_windows=int(target[1]),
            forced_vision_hw=int(target[2])))
    if len(result) != splits:
        raise ValueError('Production vision resolver returned the wrong chunk count')
    return result


def _aggregate(rollout, outputs, prompt_width):
    """Apply the original rollout prompt padding and original chunk aggregation."""
    texts, tokens, logps, terminated, prompt_chunks = [], [], [], [], []
    has_logps = True
    for output in outputs:
        prompt_tokens = np.asarray(output['prompt_tokens'])
        count = len(output['completion_tokens'])
        if count != 8 or prompt_tokens.ndim != 2 or prompt_tokens.shape[0] != count:
            raise ValueError('Grouped output does not cover a complete original chunk')
        if any(len(output[key]) != count for key in ('texts', 'completion_terminated')):
            raise ValueError('Grouped output row counts differ')
        if prompt_tokens.shape[1] < prompt_width:
            prompt_tokens = np.pad(prompt_tokens,
                ((0, 0), (prompt_width - prompt_tokens.shape[1], 0)),
                constant_values=rollout.pad_id())
        elif prompt_tokens.shape[1] > prompt_width:
            raise ValueError('Sampler returned a prompt wider than max_prompt_length; refusing truncation')
        texts.extend(output['texts'])
        tokens.extend(output['completion_tokens'])
        terminated.extend(output['completion_terminated'])
        prompt_chunks.append(prompt_tokens)
        if output['completion_logprobs'] is None:
            has_logps = False
        else:
            if len(output['completion_logprobs']) != count:
                raise ValueError('Grouped logprob row count differs')
            for row_tokens, row_logps in zip(output['completion_tokens'], output['completion_logprobs']):
                if np.asarray(row_logps).shape != np.asarray(row_tokens).shape or not np.isfinite(row_logps).all():
                    raise ValueError('Grouped generated logprobs are malformed or nonfinite')
            logps.extend(output['completion_logprobs'])
    return runtime.qwen3vl_vanilla_rollout.Qwen3VLRolloutOutput(
        text=texts, logits=None, tokens=tokens,
        left_padded_prompt_tokens=np.concatenate(prompt_chunks, axis=0),
        logprobs=logps if has_logps else None, prompt_seq_len=prompt_width,
        terminated=terminated)


def _require_invariants(sampler, params, kv_flag):
    if sampler._flattened_model_state is not params or bool(kv_update.FAST_PATH) != kv_flag:
        raise RuntimeError('Grouped benchmark changed policy parameters or the selected KV implementation')


def install():
    if os.environ.get('GEO3K_BENCHMARK_GROUPED') != '1':
        return False
    token = os.environ.get('GEO3K_DEPLOYMENT_TOKEN', '')
    if re.fullmatch('[0-9a-f]{32}', token) is None:
        print('GEO3K_GROUPED_SKIPPED=missing valid deployment identity', flush=True)
        return False
    original = runtime.generate_in_chunks
    attempted = False
    selected = 8
    runner = None
    selected_sampler = None
    selected_kv = None
    report_path = Path(os.environ['GEO3K_SHARED']) / ('grouped-decode-profile-' + token + '.json')

    def wrapped(rollout, prompt_texts, images, rollout_config, num_splits, step,
                host_config=None, progress_callback=None):
        nonlocal attempted, selected, runner, selected_sampler, selected_kv
        saved_target = getattr(rollout, '_active_vision_padding_target', None)
        saved_seed = rollout_config.seed
        try:
            reason = _unsupported(rollout, prompt_texts, images, rollout_config, num_splits)
            if reason:
                print('GEO3K_GROUPED_SKIPPED=' + json.dumps({'reason': reason}), flush=True)
                return original(
                    rollout, prompt_texts, images, rollout_config, num_splits,
                    step, host_config, **({'progress_callback': progress_callback}
                            if progress_callback is not None else {}))
            if attempted and selected == 8:
                return original(
                    rollout, prompt_texts, images, rollout_config, num_splits,
                    step, host_config, **({'progress_callback': progress_callback}
                            if progress_callback is not None else {}))
            if rollout._parameters_released:
                raise RuntimeError('Rollout parameters were released; grouped generation requires sync_from_actor')
            try:
                _assert_pinned_sources()
                chunks = _requests(rollout, prompt_texts, images, rollout_config, num_splits)
            except Exception as error:
                # No production or benchmark generation has happened in this call.
                print('GEO3K_GROUPED_SKIPPED=' + json.dumps({'reason': type(error).__name__ + ': ' + str(error)}), flush=True)
                return original(
                    rollout, prompt_texts, images, rollout_config, num_splits,
                    step, host_config, **({'progress_callback': progress_callback}
                            if progress_callback is not None else {}))
            sampler = rollout._sampler
            if not attempted:
                from grouped_benchmark import run_benchmark
                from grouped_sampler import GroupedSamplerRunner
                params, kv_flag = sampler._flattened_model_state, bool(kv_update.FAST_PATH)
                try:
                    runner = GroupedSamplerRunner(sampler)
                    # Retain complete original groups and their scalar seeds,
                    # while covering prompts across the full rollout.
                    last_chunk = len(chunks) - 1
                    benchmark_indices = (0, last_chunk // 3, (2 * last_chunk) // 3, last_chunk)
                    benchmark_requests = [chunks[index] for index in benchmark_indices]
                    report = run_benchmark(sampler, benchmark_requests, report_path,
                        runner=runner, kv_flag_getter=lambda: bool(kv_update.FAST_PATH))
                except Exception as error:
                    _require_invariants(sampler, params, kv_flag)
                    # Drop benchmark executable caches before baseline fallback.
                    jax.clear_caches()
                    attempted, selected, runner = True, 8, None
                    print('GEO3K_GROUPED_BENCHMARK_FAILED=' + json.dumps({
                        'reason': type(error).__name__ + ': ' + str(error),
                        'selected_decode_batch_size': 8}), flush=True)
                else:
                    _require_invariants(sampler, params, kv_flag)
                    if report.get('safe_to_continue') is not True:
                        raise RuntimeError('Grouped benchmark reports unsafe continuation: ' + str(report.get('status')))
                    if (report.get('proposed_decode_batch_size') not in (8, 16, 32)
                            or report.get('promotion_performed') is not False
                            or report.get('clock_injected') is not False
                            or report.get('kv_fast_path') != kv_flag):
                        raise RuntimeError('Grouped benchmark returned an invalid selection or KV identity')
                    # The benchmark API persists and read-validates before returning.
                    selected = report['proposed_decode_batch_size']
                    selected_sampler, selected_kv = sampler, kv_flag
                    attempted = True
                    if selected == 8:
                        jax.clear_caches()
                        runner = None
                    print('GEO3K_GROUPED_SELECTED=' + json.dumps({
                        'decode_batch_size': selected, 'kv_fast_path': selected_kv,
                        'report_path': str(report_path),
                        'wrapper_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}), flush=True)
            if selected == 8:
                return original(
                    rollout, prompt_texts, images, rollout_config, num_splits,
                    step, host_config, **({'progress_callback': progress_callback}
                            if progress_callback is not None else {}))
            if sampler is not selected_sampler or bool(kv_update.FAST_PATH) != selected_kv:
                raise RuntimeError('Grouped selection belongs to a different sampler or KV implementation')
            # From this point onward failures propagate. Never discard a completed
            # prefix and rerun the rollout through baseline after a partial failure.
            params = sampler._flattened_model_state
            outputs = []
            group_size = selected // 8
            for start in range(0, len(chunks), group_size):
                batch = chunks[start:start + group_size]
                begin = time.perf_counter()
                if len(batch) == group_size:
                    batch_outputs, _ = runner.generate_groups(batch)
                else:
                    batch_outputs = [sampler.generate_with_tokens(**request) for request in batch]
                _require_invariants(sampler, params, selected_kv)
                if len(batch_outputs) != len(batch):
                    raise ValueError('Grouped runner returned the wrong original chunk count')
                outputs.extend(batch_outputs)
                chunks_done = start + len(batch)
                elapsed_sec = time.perf_counter() - begin
                print('GEO3K_GROUPED_PRODUCTION=' + json.dumps({
                    'rollout_step': step, 'chunks_done': chunks_done,
                    'num_splits': num_splits, 'decode_batch_size': selected if len(batch) == group_size else 8,
                    'elapsed_sec': elapsed_sec}), flush=True)
                if progress_callback is not None:
                    progress_callback(chunks_done, num_splits, elapsed_sec)
            return _aggregate(rollout, outputs, rollout_config.max_prompt_length)
        finally:
            rollout_config.seed = saved_seed
            setter = getattr(rollout, 'set_vision_padding_target', None)
            if callable(setter):
                setter(saved_target)

    runtime.generate_in_chunks = wrapped
    return True
