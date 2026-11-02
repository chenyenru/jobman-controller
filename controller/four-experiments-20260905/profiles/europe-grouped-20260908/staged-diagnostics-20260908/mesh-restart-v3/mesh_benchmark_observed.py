"""STAGED ONLY: no-install, mesh-only complete-rollout diagnostic benchmark.

Run only inside the adapter's synchronous benchmark fence with restored full
state and no unrelated model dispatch. No promotion, cloud IO, data iteration,
checkpoint restore, global JIT cache clear, or production hook installation.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path
import re
import statistics
import time
from types import SimpleNamespace

import numpy as np

PINS = {
    'lifecycle': 'a8c6f604b3b84a08e2d0c6e676666ba538065b4805ed4ed0933533e345a95685',
    'runtime': '21c50416533be3236839c2100f7ed288a41ef482e72b7e722ace990b2f7604ee',
    'rollout': 'b1da226143fcf9fb795db26bb5004da6c988197addaa00cd4577d250e16d32ef',
    'diagnostics': 'd3fbbf172a40b521f09c12d6e57fd419933aa6800aa2608be2694bc16a931d61',
    'variants': '69724bc046730d9854bbf93c2c90fd7307be414ddf660c908046ecf73253f95f',
    'builder': '022ddbf8e443ced21535b05d626bf12d890ea9f5acf5ad73cfe38512c88c9d80',
    'kv': 'd9ca50ab8eeb735655b613daf3f2c80cfb2cc9f4d810abb2a08f17f54e791298',
    'sampler': '5aea22a0a35d36d63ffc9ec441497042c68289d423cdb3dcb1e6b2925ce061ba',
}
REPO = 'dureduck/qwen3vl-2b-geo3k-full-state-20260905'


def _digest(value):
    return hashlib.sha256(value).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()



def _local_destination(path):
    absolute = Path(path).absolute()
    if any(part.is_symlink() for part in (absolute, *absolute.parents)):
        raise ValueError('Local artifact path cannot contain symlinks')
    selected = None
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        before, after = line.split(' - ', 1)
        raw = before.split()[4]
        mount = Path(re.sub(r'\\([0-7]{3})', lambda match: chr(int(match[1], 8)), raw))
        if absolute == mount or mount in absolute.parents:
            if selected is None or len(mount.parts) > len(selected[0].parts):
                selected = (mount, after.split()[0])
    if selected is None or selected[1] not in {'ext4', 'xfs', 'btrfs', 'tmpfs', 'overlay'}:
        raise ValueError('Benchmark artifacts require verified local disk')
    return absolute


def _pinned(module, label):
    path = Path(module.__file__)
    if path.is_symlink() or path.stat().st_size > 4 * 1024 * 1024:
        raise ValueError('Invalid bounded source file: ' + label)
    data = path.read_bytes()
    if _digest(data) != PINS[label]:
        raise ValueError('Source hash differs: ' + label)
    return data


class _SilentLog:
    def info(self, *args, **kwargs):
        pass


def _original(module, label, name, class_name=None):
    """Private source function, not a production monkey patch or wrapped hook."""
    tree = ast.parse(_pinned(module, label))
    body = tree.body
    if class_name:
        body = next(node.body for node in body if isinstance(node, ast.ClassDef) and node.name == class_name)
    node = copy.deepcopy(next(node for node in body if isinstance(node, ast.FunctionDef) and node.name == name))
    node.decorator_list = []
    code = ast.fix_missing_locations(ast.Module(body=[
        ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), node], type_ignores=[]))
    namespace = dict(vars(module))
    namespace['logger'] = _SilentLog()
    exec(compile(code, str(module.__file__) + ':mesh-capture', 'exec'), namespace)
    return namespace[name]


class _Captured(BaseException):
    def __init__(self, request):
        self.request = request


class _CaptureSampler:
    def generate_with_tokens(self, **kwargs):
        raise _Captured(kwargs)


def capture_requests(rollout, prompts, images, config, num_splits, step, *, runtime_module,
                     rollout_module, chunk_count=4):
    """Run the original local planner against a no-generation recording facade.

    All production buckets are resolved exactly as the original function does;
    only 3 or 4 selected sampler requests are retained. Logging is silenced in
    private source namespaces so no fake production-progress records appear.
    """
    if (runtime_module.jax.process_count() != 1 or type(num_splits) is not int
            or num_splits < chunk_count or num_splits > 512 or chunk_count not in (3, 4)
            or len(prompts) != len(images) or len(prompts) != num_splits * 8
            or config.max_tokens_to_generate != 2048 or config.max_prompt_length != 1024
            or config.return_logprobs is not True or type(config.seed) is not int or config.seed != step):
        raise ValueError('Requires exact single-host eight-row, 1024+2048 production requests')
    if rollout._parameters_released:
        raise ValueError('Rollout parameters are unavailable')
    indices = sorted({0, num_splits // 2, num_splits - 1} if chunk_count == 3
                     else {0, num_splits // 3, 2 * num_splits // 3, num_splits - 1})
    if len(indices) != chunk_count:
        raise ValueError('Insufficient distinct production chunks')
    planner = _original(runtime_module, 'runtime', 'generate_in_chunks')
    generate = _original(rollout_module, 'rollout', 'generate', 'Qwen3VLVanillaRollout')
    recorded = []
    source_sampler = rollout._sampler
    original_target = rollout._active_vision_padding_target

    class Recorder:
        vision_hard_caps = rollout.vision_hard_caps
        target = None
        count = 0

        def measure_vision_shape(self, group):
            return rollout.measure_vision_shape(group)

        def set_vision_padding_target(self, value):
            self.target = value

        def generate(self, *, prompts, images, rollout_config):
            index = self.count
            self.count += 1
            if index in indices:
                clone = copy.copy(rollout)
                clone._sampler = _CaptureSampler()
                clone._active_vision_padding_target = self.target
                try:
                    generate(clone, prompts=prompts, images=images, rollout_config=rollout_config)
                except _Captured as captured:
                    request = captured.request
                    if (len(request['prompts']) != 8 or request['row_seeds'] is not None
                            or type(request['seed']) is not int or request['seed'] != step * 1000 + index):
                        raise ValueError('Original sampler request contract changed')
                    recorded.append((index, request))
                else:
                    raise RuntimeError('Capture did not reach the original sampler boundary')
            return SimpleNamespace(text=[], tokens=[], logprobs=[], terminated=[],
                left_padded_prompt_tokens=np.empty((0, 1024), dtype=np.int32), prompt_seq_len=1024)

    recorder = Recorder()
    # Source modifies only this copied config's seed. Source sampler is never called.
    planner(recorder, prompts, images, copy.deepcopy(config), num_splits, step, host_config=None)
    if (recorder.count != num_splits or [index for index, _ in recorded] != indices
            or rollout._sampler is not source_sampler or rollout._active_vision_padding_target != original_target):
        raise RuntimeError('Capture changed source objects or missed planned chunks')
    return recorded


def _image_hash(image):
    if isinstance(image, (list, tuple)):
        if len(image) > 8:
            raise ValueError('Too many images in a row')
        return _digest(_canonical([_image_hash(value) for value in image]))
    if isinstance(image, np.ndarray):
        if image.dtype.hasobject or image.nbytes > 16 * 1024 * 1024:
            raise ValueError('Unsupported image array')
        metadata, contents = [image.dtype.str, list(image.shape)], image.tobytes()
    else:
        from PIL import Image
        if not isinstance(image, Image.Image) or image.width * image.height > 4 * 1024 * 1024:
            raise ValueError('Unsupported image input')
        metadata, contents = [image.mode, list(image.size)], image.tobytes()
    return _digest(_canonical(metadata) + contents)


def _request_manifest(recorded):
    result = []
    for index, request in recorded:
        controls = {key: request[key] for key in ('max_new_tokens', 'temperature', 'top_p', 'top_k',
            'eos_tokens', 'seed', 'row_seeds', 'return_logprobs', 'forced_prompt_length',
            'forced_vision_length', 'forced_vision_windows', 'forced_vision_hw')}
        result.append(dict(original_chunk_index=index, original_row_range=[index * 8, (index + 1) * 8],
            prompts_sha256=_digest(_canonical(request['prompts'])),
            image_sha256=[_image_hash(image) for image in request['images']], sampling=controls))
    return result


def _materialize(output):
    result = dict(output)
    for key in ('prompt_tokens', 'token_buffer', 'token_valid_mask'):
        if result.get(key) is not None:
            result[key] = np.array(result[key], copy=True)
    for key in ('completion_tokens', 'completion_logprobs'):
        if result.get(key) is not None:
            result[key] = [np.array(value, copy=True) for value in result[key]]
    for key in ('texts', 'completion_terminated'):
        if result.get(key) is not None:
            result[key] = list(result[key])
    return result



def _check_output(output):
    required = ('texts', 'completion_tokens', 'completion_logprobs', 'completion_terminated')
    if (output.get('prompt_seq_len') != 1024
            or any(output.get(name) is None or len(output[name]) != 8 for name in required)):
        raise ValueError('Sampler output lost original prompt width or eight-row coverage')
    prompts = output.get('prompt_tokens')
    if (not isinstance(prompts, np.ndarray) or prompts.shape != (8, 1024)
            or prompts.dtype.kind not in 'iu'):
        raise ValueError('Prompt tokens must be original integer [8,1024]')
    for tokens, logps, text, terminated in zip(*(output[name] for name in
            ('completion_tokens', 'completion_logprobs', 'texts', 'completion_terminated'))):
        if (not isinstance(tokens, np.ndarray) or tokens.ndim != 1 or tokens.dtype.kind not in 'iu'
                or len(tokens) > 2048 or not isinstance(logps, np.ndarray) or logps.shape != tokens.shape
                or logps.dtype.kind != 'f' or not np.isfinite(logps).all()
                or not isinstance(text, str) or not isinstance(terminated, (bool, np.bool_))):
            raise ValueError('Invalid finite full-length sampler output')


def _receipt(path, expected_sha256, step):
    path = Path(path)
    if path.is_symlink() or path.stat().st_size > 65536:
        raise ValueError('Invalid exact receipt path')
    data = path.read_bytes()
    if _digest(data) != expected_sha256:
        raise ValueError('Restored receipt file hash differs')
    value = json.loads(data)
    required = {'schema', 'region', 'step', 'rollout_step', 'sha256', 'bytes',
        'checkpoint_commit_timestamp_nsecs', 'transport', 'repo_id', 'revision', 'filename'}
    if (not isinstance(value, dict) or set(value) != required or type(value['schema']) is not int or value['schema'] != 1
            or type(value['step']) is not int or value['step'] not in range(24, 249, 4)
            or value['rollout_step'] != value['step'] // 4 or step != value['rollout_step'] + 1
            or value['transport'] != 'huggingface' or value['repo_id'] != REPO
            or value['region'] != 'europe-west4' or type(value['bytes']) is not int or value['bytes'] <= 0
            or type(value['checkpoint_commit_timestamp_nsecs']) is not int or value['checkpoint_commit_timestamp_nsecs'] <= 0
            or not re.fullmatch('[0-9a-f]{64}', str(value['sha256']))
            or not re.fullmatch('[0-9a-f]{40}', str(value['revision']))
            or value['filename'] != f"production/checkpoint-{value['step']:06d}-{value['sha256']}.tar"):
        raise ValueError('Receipt does not match a completed European full-state boundary')
    return value


def _snapshot(rollout, model, runtime, variants):
    sampler = rollout._sampler
    return (id(sampler), variants._parameter_identity(sampler), id(sampler._compiled_prefill_model_fn),
        id(sampler._compiled_decode_fn), id(model.shard), id(runtime.generate_in_chunks),
        rollout._active_vision_padding_target)


def _execute(variants, recorded, diagnostics, *, repeats, snapshot, initial, clock, rows=None, observer=None):
    indices = [index for index, _ in recorded]
    manifest = _request_manifest(recorded)
    reference = None
    phase_reference = {}
    rows = [] if rows is None else rows
    options = dict(chunk_indices=indices, logprob_atol=1e-6, token_radius=2, max_detail_rows=16)
    for phase, variant in (('baseline_before', variants[0]), ('candidate', variants[1]), ('baseline_after', variants[0])):
        for repetition in range(-1, repeats):
            if snapshot() != initial or _request_manifest(recorded) != manifest:
                raise RuntimeError('Source sampler, inputs or globals changed before benchmark call')
            outputs, timings = [], []
            for _, request in recorded:
                call = dict(request, prompts=list(request['prompts']), images=list(request['images']))
                start = clock()
                output = _materialize(variant.generate(**call))
                elapsed = clock() - start
                if not np.isfinite(elapsed) or elapsed <= 0:
                    raise ValueError('Invalid measured duration')
                _check_output(output)
                outputs.append(output)
                timings.append(float(elapsed))
            if snapshot() != initial or _request_manifest(recorded) != manifest:
                raise RuntimeError('Source sampler, inputs or globals changed during benchmark call')
            if repetition == -1 and observer is not None:
                # Host-only notification after source/input checks and outside
                # variant.run/timing. Output copies isolate acceptance evidence.
                observer(phase,
                    [(index, dict(request, prompts=list(request['prompts']), images=list(request['images'])))
                     for index, request in recorded],
                    [_materialize(value) for value in outputs])
                if snapshot() != initial or _request_manifest(recorded) != manifest:
                    raise RuntimeError('Observer changed source state or production inputs')
            if reference is None:
                reference = outputs
            first = phase_reference.setdefault(phase, outputs)
            details = diagnostics.compare_outputs(reference, outputs, **options)
            repeat = diagnostics.compare_outputs(first, outputs,
                **dict(options, logprob_atol=0.0, token_radius=0, max_detail_rows=1))
            row = dict(phase=phase, warmup=repetition == -1, repetition=max(0, repetition),
                seconds=sum(timings), chunk_seconds=timings, diagnostics=details,
                self_repeat=dict(exact=repeat['exact_output_fingerprint_matches'],
                    reference_sha256=repeat['reference']['output_sha256'],
                    output_sha256=repeat['candidate']['output_sha256'],
                    first_difference=repeat['first_difference']))
            rows.append(row)
    measured = {phase: [row['seconds'] for row in rows if row['phase'] == phase and not row['warmup']]
        for phase in ('baseline_before', 'candidate', 'baseline_after')}
    medians = {phase: statistics.median(values) for phase, values in measured.items()}
    exact = all(row['diagnostics']['exact_output_fingerprint_matches'] is True
                and row['self_repeat']['exact'] is True for row in rows)
    return dict(rows=rows, median_seconds=medians, exact_outputs_across_all_calls=exact,
        timing_comparison_eligible=exact,
        relative_time_reduction_percent=(100 * (1 - medians['candidate'] /
            statistics.median([medians['baseline_before'], medians['baseline_after']]))) if exact else None,
        timing_comparison_reason='exact outputs only; full numerical acceptance remains separate' if exact
            else 'outputs differ or are invalid; no speedup inference')


def run_benchmark(rollout, prompts, images, config, num_splits, step, *, claim_token,
                  receipt_path, receipt_file_sha256, report_path, runtime_module, rollout_module,
                  model_module, sampler_module, variant_module, builder_module, diagnostics_module,
                  kv_module=None, chunk_count=4, repeats=3, clock=time.perf_counter, observer=None, lifecycle_module=None):
    if type(repeats) is not int or repeats not in (2, 3) or not re.fullmatch('[0-9a-f]{32}', claim_token):
        raise ValueError('Invalid bounded benchmark identity or repeat count')
    path = _local_destination(report_path)
    _local_destination(receipt_path)
    if path.exists() or path.is_symlink():
        raise ValueError('Report already exists; benchmark will not repeat or overwrite it')
    if lifecycle_module is None:
        raise ValueError('The reviewed clone lifecycle helper is required')
    modules = dict(lifecycle=lifecycle_module, runtime=runtime_module, rollout=rollout_module, sampler=sampler_module,
        variants=variant_module, builder=builder_module, diagnostics=diagnostics_module)
    if kv_module is not None:
        modules['kv'] = kv_module
    for label, module in modules.items():
        _pinned(module, label)
    receipt = _receipt(receipt_path, receipt_file_sha256, step)
    initial = _snapshot(rollout, model_module, runtime_module, variant_module)
    config_before = copy.deepcopy(vars(config))
    recorded = capture_requests(rollout, prompts, images, config, num_splits, step,
        runtime_module=runtime_module, rollout_module=rollout_module, chunk_count=chunk_count)
    manifest = _request_manifest(recorded)
    variants = variant_module.make_mesh_variants(rollout._sampler, model_module, sampler_module, kv_module=kv_module)
    try:
        report = dict(schema=1, claim_token=claim_token, rollout_step=step, status='running',
            benchmark_only=True, promotion=False, numerical_acceptance='not evaluated',
            full_length_generation_limit=2048, chunk_count=chunk_count, measured_repetitions=repeats,
            checkpoint=receipt, receipt_file_sha256=receipt_file_sha256, source_sha256={label: PINS[label] for label in modules},
            loaded_model_sha256=_digest(Path(model_module.__file__).read_bytes()),
            harness_sha256=_digest(Path(__file__).read_bytes()), requests=manifest,
            request_manifest_sha256=_digest(_canonical(manifest)),
            process_local_parameter_identity_sha256=_digest(repr(initial[1]).encode()),
            timing_scope='original sampler generation plus host materialization; excludes planning and diagnostics',
            kv_fast_path=False, grouped_decode=False, sequence=['baseline_before', 'candidate', 'baseline_after'])
        report['rows'] = []
        try:
            result = _execute(variants, recorded, diagnostics_module, repeats=repeats,
                snapshot=lambda: _snapshot(rollout, model_module, runtime_module, variant_module),
                initial=initial, clock=clock, rows=report['rows'], observer=observer)
            if vars(config) != config_before or _snapshot(rollout, model_module, runtime_module, variant_module) != initial:
                raise RuntimeError('Original production inputs or sampler changed')
            report.update(result, status='completed', source_originals_unchanged=True)
        except Exception as error:
            report.update(status='failed', error_type=type(error).__name__,
                source_originals_unchanged=(_snapshot(rollout, model_module, runtime_module, variant_module) == initial),
                timing_comparison_eligible=False, relative_time_reduction_percent=None)
    finally:
        disposal = lifecycle_module.dispose_variants(variants, rollout._sampler, variant_module)
    report['clone_disposal'] = disposal
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as output:
        output.write(_canonical(report) + b'\n')
    return report
