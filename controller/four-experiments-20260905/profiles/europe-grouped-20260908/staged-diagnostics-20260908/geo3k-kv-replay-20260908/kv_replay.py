"""Staged diagnostic replay; never installs itself or promotes an optimization.

Call only at a quiescent boundary after a verified restore, before production.
The original scalar sampler supplies teacher tokens. Separate fresh one-step
JITs compare KV variants on identical inputs; this is not the production while
loop's exact compilation or a performance benchmark. No array donation occurs.
"""
from __future__ import annotations

import ast
import copy
import contextlib
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import time
import types

import jax
import jax.numpy as jnp
import numpy as np

SAMPLER_SHA256 = '5aea22a0a35d36d63ffc9ec441497042c68289d423cdb3dcb1e6b2925ce061ba'


def _decode_with_logits(sampler, module):
    """Original _decode_step, with its existing logits added to the return."""
    path = Path(module.__file__)
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != SAMPLER_SHA256:
        raise RuntimeError('Refusing replay of an unreviewed sampler source')
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Qwen3VLSampler')
    fn = copy.deepcopy(next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_decode_step'))
    returns = [n for n in ast.walk(fn) if isinstance(n, ast.Return)]
    if (len(returns) != 1 or not isinstance(returns[0].value, ast.Call)
            or not isinstance(returns[0].value.func, ast.Name)
            or returns[0].value.func.id != '_SamplingState'):
        raise RuntimeError('Original decode return boundary changed')
    returns[0].value = ast.Tuple(elts=[returns[0].value, ast.Name(id='logits', ctx=ast.Load())], ctx=ast.Load())
    fn.name = '_diagnostic_decode_step'
    fn.decorator_list = []
    namespace = dict(vars(module))
    extracted = ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(
        module='__future__', names=[ast.alias(name='annotations')], level=0), fn], type_ignores=[]))
    exec(compile(extracted, str(path) + ':diagnostic', 'exec'), namespace)
    method = types.MethodType(namespace[fn.name], sampler)
    return jax.jit(lambda params, state, eos: method(params, state, eos))


def _source_identity(module):
    filename = getattr(module, '__file__', None)
    if not isinstance(filename, str):
        return {'available': False}
    with Path(filename).open('rb') as stream:
        contents = stream.read(4 * 1024**2 + 1)
    if len(contents) > 4 * 1024**2:
        raise ValueError('Diagnostic source exceeds bounded read limit')
    return dict(available=True, file=Path(filename).name, sha256=hashlib.sha256(contents).hexdigest())


def make_variant_context(model_module, baseline_helper, candidate_helper):
    """Temporarily bind a reviewed helper for fresh replay JITs only.

    Model overlays import update_kv_cache by value, so changing a different
    module's flag alone is insufficient. This context restores the exact model
    binding and selected helper's flag even when tracing fails. Call quiescently.
    """
    if not callable(getattr(model_module, 'update_kv_cache', None)):
        raise ValueError('Model does not expose the reviewed KV overlay binding')
    for helper in (baseline_helper, candidate_helper):
        if type(getattr(helper, 'FAST_PATH', None)) is not bool or not callable(getattr(helper, 'update_kv_cache', None)):
            raise ValueError('Variant helper must preserve the FAST_PATH/update_kv_cache API')

    @contextlib.contextmanager
    def variant(fast):
        selected = candidate_helper if fast else baseline_helper
        binding, flag = model_module.update_kv_cache, selected.FAST_PATH
        model_module.update_kv_cache = selected.update_kv_cache
        selected.FAST_PATH = fast
        try:
            yield
            if model_module.update_kv_cache is not selected.update_kv_cache or selected.FAST_PATH is not fast:
                raise RuntimeError('Selected KV helper binding or flag changed during replay')
        finally:
            model_module.update_kv_cache = binding
            selected.FAST_PATH = flag
    variant.provenance = dict(model=_source_identity(model_module),
        baseline_helper=_source_identity(baseline_helper), candidate_helper=_source_identity(candidate_helper))
    return variant


class SamplerBackend:
    """Own disposable clones/JITs, sharing read-only parameters with the sampler."""
    production = True

    def __init__(self, sampler):
        self.sampler = sampler
        self.module = importlib.import_module('qwen3vl.sampler')
        self.phases = importlib.import_module('sampler_phases')
        self.model_module = self.module.model_lib
        self.clones = {}
        self.decode_fns = {}
        self.prefill_logits = {}
        self.prefill_kwargs = None
        for fast in (False, True):
            clone = copy.copy(sampler)
            # A fresh closure ensures no production JIT captures the replay flag.
            model = clone._prefill_model_fn
            clone._compiled_prefill_model_fn = jax.jit(lambda *args, model=model: model(*args))
            execute = clone._run_compiled_prefill_model
            def capture(*args, fast=fast, execute=execute):
                logits, cache = execute(*args)
                self.prefill_logits[fast] = logits
                return logits, cache
            clone._run_compiled_prefill_model = capture
            self.clones[fast] = clone
            self.decode_fns[fast] = _decode_with_logits(clone, self.module)

    def parameters(self):
        return self.sampler._flattened_model_state

    def prepare_reference(self, request):
        clone = self.clones[False]
        original = clone._prefill
        def capture(**kwargs):
            self.prefill_kwargs = dict(kwargs)
            return original(**kwargs)
        clone._prefill = capture
        prepared = self.phases.prepare(clone, **dict(request))
        return prepared.state, prepared.prompt_tokens, prepared.eos_ids, self.prefill_logits.pop(False)

    def prepare_candidate(self):
        if self.prefill_kwargs is None:
            raise RuntimeError('Reference preparation must provide identical encoded inputs first')
        state = self.clones[True]._prefill(**self.prefill_kwargs)
        logits = self.prefill_logits.pop(True)
        # Encoded images/vision grids are no longer retained after both prefills.
        self.prefill_kwargs = None
        return state, logits

    def decode(self, fast, state, eos):
        return self.decode_fns[fast](self.parameters(), state, eos)

    def close(self):
        # Clear only disposable replay compilation caches, never global caches.
        functions = list(self.decode_fns.values())
        functions += [clone._compiled_prefill_model_fn for clone in self.clones.values()]
        for function in functions:
            function.clear_cache()
        self.prefill_kwargs = None
        self.prefill_logits.clear()
        self.clones.clear()
        self.decode_fns.clear()


def _leaf_metrics(first, second):
    if first.size == 0 or second.size == 0:
        raise ValueError('Diagnostic comparisons require nonempty array leaves')
    if first.shape != second.shape or first.dtype != second.dtype:
        raise ValueError('Compared arrays differ in shape or dtype')
    finite = jnp.isfinite(first) & jnp.isfinite(second)
    different = (first != second) | ~finite
    count = jnp.sum(different, dtype=jnp.int32)
    index = jnp.argmax(different.reshape(-1)).astype(jnp.int32)
    delta = jnp.abs(first.astype(jnp.float32) - second.astype(jnp.float32))
    maximum = jnp.max(jnp.where(finite, delta, jnp.inf))
    return count, index, maximum, jnp.sum(~finite, dtype=jnp.int32)


class Comparator:
    """Device reductions only; at most two scalar array values per bad leaf."""
    def __init__(self):
        self.compare = jax.jit(lambda first, second: jax.tree.map(_leaf_metrics, first, second))

    def __call__(self, first, second, *, max_details=4):
        a, structure = jax.tree.flatten_with_path(first)
        b, other = jax.tree.flatten_with_path(second)
        if structure != other:
            raise ValueError('Compared pytrees have different structures')
        metrics = self.compare(first, second)
        # Stop at the original leaves, even for a caller's tuple-of-four tree.
        values = structure.flatten_up_to(metrics)
        details, differing, nonfinite, maximum = [], 0, 0, 0.0
        entries = sorted(zip(a, b, values), key=lambda item: [int(x) if x.isdigit() else x
            for x in re.split(r'(\d+)', jax.tree_util.keystr(item[0][0]))])
        for (path, left), (_, right), value in entries:
            count, index, delta, bad = [np.asarray(item).item() for item in value]
            differing += int(count)
            nonfinite += int(bad)
            maximum = max(maximum, float(delta))
            if count and len(details) < max_details:
                location = tuple(int(x) for x in np.unravel_index(int(index), left.shape))
                left_value = np.asarray(left[location]).item()
                right_value = np.asarray(right[location]).item()
                def scalar(value):
                    return value if math.isfinite(value) else str(value)
                details.append(dict(path=jax.tree_util.keystr(path), shape=list(left.shape), dtype=str(left.dtype),
                    unequal_elements=int(count), nonfinite_elements=int(bad), first_index=list(location),
                    reference=scalar(left_value), candidate=scalar(right_value),
                    max_abs_error=float(delta) if math.isfinite(delta) else None))
        return dict(exact=differing == 0, unequal_elements=differing, nonfinite_elements=nonfinite,
                    max_abs_error=maximum if math.isfinite(maximum) else None, first_differences=details)

    def close(self):
        self.compare.clear_cache()


def _identity(path, expected_step):
    with Path(path).open('rb') as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError('Restore receipt exceeds bounded diagnostic metadata limit')
    receipt = json.loads(raw)
    if (type(receipt.get('step')) is not int or receipt['step'] != expected_step
            or type(receipt.get('rollout_step')) is not int or receipt['rollout_step'] != expected_step // 4
            or type(receipt.get('bytes')) is not int or receipt['bytes'] <= 0
            or not isinstance(receipt.get('sha256'), str)
            or re.fullmatch('[0-9a-f]{64}', receipt['sha256']) is None):
        raise ValueError('Receipt does not identify the expected restored full state')
    identity = {name: receipt[name] for name in ('step', 'rollout_step', 'bytes', 'sha256')}
    for name in ('transport', 'repo_id', 'revision', 'filename', 'region'):
        value = receipt.get(name)
        if isinstance(value, str) and len(value) <= 2048:
            identity[name] = value
    return dict(file=Path(path).name, receipt_sha256=hashlib.sha256(raw).hexdigest(), identity=identity)


def _persist(path, report):
    payload = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, 'wb') as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    if Path(path).read_bytes() != payload:
        raise RuntimeError('Diagnostic report readback differs')


def run_replay(sampler, request, report_path, *, receipt_path, expected_checkpoint_step=24,
               max_decode_steps=2047, max_seconds=600, variant_context=None,
               _backend=None, _kv_module=None):
    """Diagnose first exact difference in one complete eight-row production request.

    Must run quiescently before production: FAST_PATH is temporarily changed while
    fresh diagnostic JITs compile, then restored in finally. No training/sampler
    state or RNG is advanced. max_seconds is a soft check at decode-loop
    boundaries, not a way to interrupt prefill or a hung compiler/device.
    The full1024+2048 input contract
    stays unchanged even when a diagnostic step/time budget ends the replay.
    variant_context(fast) may bind a separately reviewed helper; use
    make_variant_context for an automatically restored model/helper binding.
    Test backend injection is explicitly labeled non-production in the report.
    """
    if jax.process_count() != 1:
        raise ValueError('Diagnostic replay requires a single host')
    if (isinstance(request.get('prompts'), str) or len(request.get('prompts', ())) != 8
            or type(request.get('seed')) is not int or request.get('row_seeds') is not None
            or request.get('forced_prompt_length') != 1024 or request.get('max_new_tokens') != 2048
            or request.get('return_logprobs') is not True):
        raise ValueError('Replay requires the exact eight-row scalar-seed 1024+2048 production request')
    if request.get('images') is not None and len(request['images']) != 8:
        raise ValueError('Images must match the eight original rows')
    if type(max_decode_steps) is not int or not 0 <= max_decode_steps <= 2047:
        raise ValueError('Invalid bounded decode step count')
    if isinstance(max_seconds, bool) or not isinstance(max_seconds, (int, float)) or not 0 < max_seconds <= 3600:
        raise ValueError('Diagnostic wall-time budget must be between zero and one hour')
    if type(expected_checkpoint_step) is not int or expected_checkpoint_step < 4 or expected_checkpoint_step % 4:
        raise ValueError('Expected checkpoint step must be a complete four-update rollout boundary')
    report_path = Path(report_path)
    if report_path.exists():
        raise FileExistsError(report_path)
    checkpoint = _identity(receipt_path, expected_checkpoint_step)
    kv = _kv_module if _kv_module is not None else importlib.import_module('kv_update')
    saved_flag = kv.FAST_PATH
    if type(saved_flag) is not bool:
        raise ValueError('KV selection flag must be boolean')
    backend = _backend if _backend is not None else SamplerBackend(sampler)
    if variant_context is None and backend.production and getattr(backend.model_module, 'update_kv_cache', None) is not kv.update_kv_cache:
        backend.close()
        raise RuntimeError('Loaded model is not bound to the selected KV helper; provide an explicit variant context')
    params = backend.parameters()
    comparator = Comparator()
    began = time.monotonic()
    report = dict(schema=1, diagnostic_only=True, promotion_performed=False,
        production_backend=bool(backend.production), jax_backend=jax.default_backend(), checkpoint=checkpoint,
        scalar_seed=request['seed'], max_new_tokens=2048, forced_prompt_length=1024,
        max_decode_steps=max_decode_steps, soft_wall_time_budget_seconds=max_seconds,
        prompts_sha256=hashlib.sha256(json.dumps(request['prompts'], ensure_ascii=False).encode()).hexdigest(),
        helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        sampler_source_sha256=SAMPLER_SHA256, initial_kv_flag=saved_flag,
        loaded_kv_helper=_source_identity(kv),
        loaded_model=_source_identity(backend.model_module) if backend.production else None,
        sampler_phases_helper=_source_identity(backend.phases) if backend.production else None,
        variant_provenance=getattr(variant_context, 'provenance', None),
        sampling={name: request.get(name, 1.0 if name == 'temperature' else None)
                  for name in ('temperature', 'top_p', 'top_k', 'forbidden_tokens')},
        vision_targets={name: request.get(name) for name in
            ('forced_vision_length', 'forced_vision_windows', 'forced_vision_hw')},
        images_present=request.get('images') is not None,
        status='running', compared_decode_steps=0, first_divergence=None,
        compilation_note='Separate instrumented one-step JITs; not production while-loop fusion or a speed benchmark.')

    def execute(fast, callback):
        if backend.parameters() is not params:
            raise RuntimeError('Sampler parameter object changed during diagnostic replay')
        with variant_context(fast) if variant_context is not None else contextlib.nullcontext():
            kv.FAST_PATH = fast
            result = callback()
            jax.block_until_ready(result)
            if backend.parameters() is not params or kv.FAST_PATH is not fast:
                raise RuntimeError('Parameter or KV flag invariant changed during diagnostic replay')
            return result

    def compare(phase, reference, candidate, reference_logits, candidate_logits):
        clock = int(np.asarray(reference.decoding_step))
        ref_tokens = reference.token_buffer[:, clock]
        proposed_tokens = candidate.token_buffer[:, clock]
        if not np.array_equal(np.asarray(reference.seed), np.asarray(candidate.seed)):
            raise RuntimeError('Original scalar sampling RNG advanced differently')
        def selected_logps(logits):
            values = jax.nn.log_softmax(logits[:, -1, :].astype(jnp.float32), axis=-1)
            return jnp.take_along_axis(values, ref_tokens[:, None], axis=-1)[:, 0]
        record = dict(phase=phase, token_buffer_index=clock,
            kv_write_range=[0, reference.num_input_tokens] if phase == 'prefill' else [clock - 1, clock],
            logits=comparator(reference_logits, candidate_logits),
            cache=comparator(reference.cache, candidate.cache),
            teacher_token_logprobs=comparator(selected_logps(reference_logits), selected_logps(candidate_logits)),
            sampled_tokens_equal=bool(np.array_equal(np.asarray(ref_tokens), np.asarray(proposed_tokens))))
        record['stored_sampled_logprobs'] = (comparator(
            reference.sampled_logprobs_buffer[:, clock], candidate.sampled_logprobs_buffer[:, clock])
            if record['sampled_tokens_equal'] else None)
        if not record['sampled_tokens_equal']:
            record.update(reference_sampled_tokens=np.asarray(ref_tokens).tolist(),
                          candidate_sampled_tokens=np.asarray(proposed_tokens).tolist())
        if (not all(record[name]['exact'] for name in ('logits', 'cache', 'teacher_token_logprobs'))
                or not record['sampled_tokens_equal']
                or record['stored_sampled_logprobs'] is not None and not record['stored_sampled_logprobs']['exact']):
            report['first_divergence'] = record
            report['status'] = 'divergence'
            return False
        return True

    try:
        reference, prompts, eos, reference_logits = execute(False, lambda: backend.prepare_reference(dict(request)))
        candidate, candidate_logits = execute(True, backend.prepare_candidate)
        report['prompt_tokens_sha256'] = hashlib.sha256(np.asarray(prompts).tobytes()).hexdigest()
        report['eos_ids'] = np.asarray(eos).tolist()
        if (reference.num_input_tokens != 1024 or reference.total_sampling_steps != 3072
                or reference.token_buffer.shape != (8, 3072)):
            raise ValueError('Prepared state changed the production sequence dimensions')
        matched = compare('prefill', reference, candidate, reference_logits, candidate_logits)
        # Carry only candidate KV forward: teacher tokens, structural validity,
        # positions, EOS state and scalar RNG are exactly the reference state.
        candidate = reference.replace(cache=candidate.cache)
        del reference_logits, candidate_logits
        while matched:
            if bool(np.all(np.asarray(reference.done))) or int(np.asarray(reference.decoding_step)) >= reference.total_sampling_steps - 1:
                report['status'] = 'matched_completed'
                break
            if report['compared_decode_steps'] >= max_decode_steps:
                report['status'] = 'step_limit_reached'
                break
            if time.monotonic() - began >= max_seconds:
                report['status'] = 'time_limit_reached'
                break
            reference, reference_logits = execute(False, lambda: backend.decode(False, reference, eos))
            candidate, candidate_logits = execute(True, lambda: backend.decode(True, candidate, eos))
            report['compared_decode_steps'] += 1
            matched = compare('decode', reference, candidate, reference_logits, candidate_logits)
            candidate = reference.replace(cache=candidate.cache)
            del reference_logits, candidate_logits
        report['teacher_token_buffer_sha256'] = hashlib.sha256(np.asarray(reference.token_buffer).tobytes()).hexdigest()
    finally:
        kv.FAST_PATH = saved_flag
        backend.close()
        comparator.close()
    report['kv_flag_restored'] = kv.FAST_PATH is saved_flag
    report['parameters_unchanged'] = backend.parameters() is params
    report['elapsed_seconds_including_compilation_and_diagnostics'] = time.monotonic() - began
    _persist(report_path, report)
    return report
