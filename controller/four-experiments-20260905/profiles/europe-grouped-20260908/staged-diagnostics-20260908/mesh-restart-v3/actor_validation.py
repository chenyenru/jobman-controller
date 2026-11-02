"""Staged, report-only same-weight actor scoring. No hook installation or promotion.

Caller must hold the synchronous pre-update adapter fence: no other model work,
variant calls, optimizer updates, data iteration or parameter sync may overlap.
Construct the backend at the first rollout hook AFTER restore and actor->sampler
sync, not in build_rollout_engine (which precedes restore). That factory may only
capture the actor object, processor, model config and actor mesh for later use.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
from pathlib import Path
import threading
import time

import numpy as np

PINS = {
    'data': '6fa8e6f79012206597addac9d1b97ca676bd2027ff57636e9566d7bbdb21377e',
    'training': 'a17eae0c0e800e206db43c069dae051a574a312fe762e2bff6be6d1b8f38c127',
    'runner': '6af59d12f13cfdd153d13f74bc65907b4bf812e9246a45eeea0b473b4b39aabc',
    'runtime': '21c50416533be3236839c2100f7ed288a41ef482e72b7e722ace990b2f7604ee',
    'utils': 'f4ad889a027d494011a7c3f7494f1c0432606d320d170cdd128390d172b0b89d',
    'metrics': '5f60a9e4082e5081348108b7a731c231b65d7d032d8b8bfa931261416a011b3a',
    'variants': '69724bc046730d9854bbf93c2c90fd7307be414ddf660c908046ecf73253f95f',
}
PHASES = ('baseline_before', 'candidate', 'baseline_after')


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _source_hash(module):
    path = Path(module.__file__)
    if path.is_symlink():
        raise ValueError('Source symlink unsupported')
    with path.open('rb') as stream:
        data = stream.read(4 * 1024 * 1024 + 1)
    if len(data) > 4 * 1024 * 1024:
        raise ValueError('Source file exceeds bound')
    return _sha(data)


def _pin(module, label):
    if _source_hash(module) != PINS[label]:
        raise ValueError('Source hash differs: ' + label)


def _state_identity(nnx, jax, actor):
    """All NNX variable leaves, including any RNG state; no device materialization."""
    leaves, tree = jax.tree.flatten(nnx.state(actor))
    return (str(tree), tuple((id(x), tuple(x.shape), str(x.dtype), str(getattr(x, 'sharding', None)))
                            for x in leaves))


def _variable_identity(nnx, jax, actor):
    variables = jax.tree.leaves(nnx.variables(actor), is_leaf=lambda value: isinstance(value, nnx.Variable))
    if not variables or any(not isinstance(value, nnx.Variable) for value in variables):
        raise ValueError('Expected an all-Variable NNX state view')
    return tuple((type(value).__module__, type(value).__qualname__, id(value)) for value in variables)


class CanonicalActorBackend:
    """Calls the existing actor APIs, outside mesh variant bindings.

    progress_getter must read the adapter's in-process restore/pre-update fence,
    not infer progress from a checkpoint receipt or return a constant. Its exact
    schema is shown in README.md. No optimizer object is accepted or retained.
    """
    def __init__(self, *, actor, actor_mesh, processor, model_config, config,
                 data_module, training_module, runner_module, runtime_module,
                 utils_module, model_module, variant_module, metrics_module,
                 progress_getter, jax_module=None, nnx_module=None):
        if jax_module is None:
            import jax as jax_module
        if nnx_module is None:
            from flax import nnx as nnx_module
        self.actor, self.mesh, self.processor = actor, actor_mesh, processor
        self.model_config, self.config = model_config, config
        self.data, self.training, self.runner = data_module, training_module, runner_module
        self.runtime, self.utils, self.model = runtime_module, utils_module, model_module
        self.variants, self.metrics = variant_module, metrics_module
        self.jax, self.nnx = jax_module, nnx_module
        self.progress_getter = progress_getter
        self.owner_thread = threading.get_ident()
        modules = dict(data=self.data, training=self.training, runner=self.runner,
            runtime=self.runtime, utils=self.utils, variants=self.variants, metrics=self.metrics)
        for label, module in modules.items():
            _pin(module, label)
        if (self.jax.process_count() != 1 or len(self.jax.devices()) != 8
                or any(device.platform != 'tpu' for device in self.jax.devices())
                or tuple(self.mesh.axis_names) != ('fsdp', 'tp')
                or tuple(self.mesh.devices.shape) != (1, 8)
                or {id(device) for device in self.mesh.devices.flat} != {id(device) for device in self.jax.devices()}
                or tuple(config.mesh_shape) != (1, 8)
                or config.dataset_task != 'geo3k' or config.completion_micro_batch_size != 1
                or config.max_seq_len != 3072 or tuple(config.train_seq_len_buckets) != (3072,)
                or any(type(x) is not int or x < 1 for x in
                    (config.forced_vision_length, config.forced_vision_windows, config.forced_vision_hw))):
            raise ValueError('Only the current single-host TPU8 actor TP8 / microbatch1 / seq3072 configuration is supported')
        if self.variants._ACTIVE is not None:
            raise RuntimeError('Cannot arm actor validation inside variant bindings')
        if self.data.encode_batch is not self.utils.encode_batch:
            raise RuntimeError('Actor data encoder is not the original utils binding')
        self.shard = self.model.shard
        self.functions = self._functions()
        self.initial_state = _state_identity(self.nnx, self.jax, self.actor)
        self.initial_variables = _variable_identity(self.nnx, self.jax, self.actor)
        self.initial_progress = self._progress()
        self.config_values = self._config_values()
        self.provenance = dict(source_sha256={label: PINS[label] for label in modules},
            loaded_model_sha256=_source_hash(self.model),
            validator_sha256=_sha(Path(__file__).read_bytes()),
            process_local_actor_state_identity_sha256=_sha(repr(self.initial_state).encode()),
            actor_mesh=dict(axis_names=list(self.mesh.axis_names), shape=list(self.mesh.devices.shape)),
            restored_pre_update_fence=dict(self.initial_progress),
            scoring_model='fresh nnx.merge(copy=True) clone; source actor never passed to nnx.jit',
            clone_initial_arrays='exact source objects; all NNX Variable wrappers must be separate')
        self.check()

    def _functions(self):
        return tuple(id(x) for x in (self.data.build_exact_trajectory,
            self.data.validate_and_align_behavior_logps, self.training.logps_step,
            self.runner._global_actor_model_inputs, self.runtime.resolve_process_actor_vision_targets,
            self.runtime.block_until_ready, self.utils.encode_batch, self.data.encode_batch))

    def _config_values(self):
        return (tuple(self.config.mesh_shape), self.config.dataset_task,
            self.config.completion_micro_batch_size, self.config.max_seq_len,
            tuple(self.config.train_seq_len_buckets), self.config.forced_vision_length,
            self.config.forced_vision_windows, self.config.forced_vision_hw,
            self.config.clip_eps_low, self.config.clip_eps_high,
            id(self.model_config), id(self.model_config.vision_config), id(self.processor))

    def _progress(self):
        value = self.progress_getter()
        keys = {'optimizer_step', 'completed_rollout_step', 'rollout_step',
                'restored_actor_synced', 'pre_update_fence_active'}
        if (not isinstance(value, dict) or set(value) != keys
                or any(type(value[x]) is not int or value[x] < 0 for x in
                       ('optimizer_step', 'completed_rollout_step', 'rollout_step'))
                or value['rollout_step'] != value['completed_rollout_step'] + 1
                or value['restored_actor_synced'] is not True
                or value['pre_update_fence_active'] is not True):
            raise ValueError('A live restored and synced pre-update progress fence is required')
        return dict(value)

    def check(self):
        if (threading.get_ident() != self.owner_thread or self.variants._ACTIVE is not None
                or self.model.shard is not self.shard or self._functions() != self.functions
                or self._config_values() != self.config_values
                or self._progress() != self.initial_progress
                or _state_identity(self.nnx, self.jax, self.actor) != self.initial_state
                or _variable_identity(self.nnx, self.jax, self.actor) != self.initial_variables):
            raise RuntimeError('Actor state, progress, original functions, thread or variant binding changed')

    def _scoring_clone(self):
        self.check()
        graphdef, state = self.nnx.split(self.actor)
        # Flax0.12.4 merge defaults copy=False, which ALIASES Variable wrappers.
        # copy=True copies wrappers while sharing immutable array objects.
        clone = self.nnx.merge(graphdef, state, copy=True)
        cloned_variables = _variable_identity(self.nnx, self.jax, clone)
        if (clone is self.actor or type(clone) is not type(self.actor)
                or self.nnx.graphdef(clone) != graphdef
                or _state_identity(self.nnx, self.jax, clone) != self.initial_state
                or [item[:2] for item in cloned_variables] != [item[:2] for item in self.initial_variables]
                or {item[2] for item in cloned_variables} & {item[2] for item in self.initial_variables}):
            raise RuntimeError('Scoring clone must share exact immutable arrays and have separate Variable wrappers')
        self.check()
        return clone

    def score(self, row):
        self.check()
        old_padding = self.processor.tokenizer.padding_side
        tokens, logps = [row['tokens']], [row['logps']]
        scoring_actor = None
        try:
            encoded = self.data.build_exact_trajectory(self.processor, [row['prompt']], [row['image']],
                row['prompt_tokens'][None, :], tokens,
                vcfg=self.model_config.vision_config, max_seq_len=3072)
            if np.shape(encoded.input_tokens) != (1, 3072):
                raise ValueError('Canonical trajectory shape changed')
            behavior = self.data.validate_and_align_behavior_logps(tokens, logps, encoded.completion_mask)
            self.runtime.block_until_ready(encoded.positions)
            targets = self.runtime.resolve_process_actor_vision_targets([encoded], config=self.config,
                phase='report_only_mesh_actor_consistency', max_patches=self.config.forced_vision_length,
                max_windows=self.config.forced_vision_windows, max_hw=self.config.forced_vision_hw,
                spatial_merge_size=self.model_config.vision_config.spatial_merge_size)
            if len(targets) != 1:
                raise ValueError('Unexpected actor vision target count')
            self.check()
            scoring_actor = self._scoring_clone()
            # Legacy actor mesh is intentional. No variant.run or jax.set_mesh here.
            with self.mesh:
                inputs = self.runner._global_actor_model_inputs(self.mesh, encoded,
                    vision_padding_target=targets[0])
                actor_logps = self.training.logps_step(scoring_actor, **inputs)
                self.runtime.block_until_ready(actor_logps)
                self.runtime.block_until_ready(self.nnx.state(scoring_actor))
                actor_logps = np.array(self.jax.device_get(actor_logps), copy=True)
            self.check()
            metrics = self.metrics.summarize_actor_behavior(actor_logps, behavior,
                np.asarray(encoded.completion_mask), input_tokens=np.asarray(encoded.input_tokens),
                completion_tokens=tokens, completion_logps=logps, eos_ids=row['eos_ids'],
                clip_epsilon_low=self.config.clip_eps_low, clip_epsilon_high=self.config.clip_eps_high)
            return dict(metrics=metrics, actor_vision_padding_target=list(map(int, targets[0])),
                        actor_logps=actor_logps, behavior=behavior,
                        completion_mask=np.array(encoded.completion_mask, copy=True),
                        input_tokens=np.array(encoded.input_tokens, copy=True))
        finally:
            # Drop clone ownership only; initial arrays may alias the live actor,
            # so never array.delete(), mutate state back, or clear production JITs.
            had_clone = scoring_actor is not None
            scoring_actor = None
            if had_clone:
                gc.collect()
            self.processor.tokenizer.padding_side = old_padding
            self.check()


def _readonly(value):
    result = np.array(value, copy=True)
    result.setflags(write=False)
    return result


class ActorValidationSession:
    """Collect selected host outputs at warm-pass observers; score only afterwards.

    Fixed selection is chosen before seeing outputs. Default rows0/7 in each of
    four chunks give8 histories per variant,16actor calls. No token truncation.
    max_seconds is a soft wall budget checked between indivisible actor calls;
    an outstanding compile/device call cannot be safely interrupted here.
    """
    def __init__(self, backend, *, benchmark_module, checkpoint_identity,
                 selected_rows=(0, 7), max_seconds=600.0, clock=time.perf_counter):
        selected_rows = tuple(selected_rows)
        if (not selected_rows or len(selected_rows) > 8 or len(set(selected_rows)) != len(selected_rows)
                or tuple(sorted(selected_rows)) != selected_rows
                or any(type(row) is not int or not 0 <= row < 8 for row in selected_rows)
                or isinstance(max_seconds, bool) or not np.isfinite(max_seconds) or not 0 < max_seconds <= 1800):
            raise ValueError('Invalid fixed selection or soft wall budget')
        # Keep provenance explicit and bounded; do not accept arbitrary receipt fields/credentials.
        if (set(checkpoint_identity) != {'receipt_file_sha256', 'optimizer_step', 'rollout_step'}
                or not isinstance(checkpoint_identity['receipt_file_sha256'], str)
                or len(checkpoint_identity['receipt_file_sha256']) != 64
                or any(x not in '0123456789abcdef' for x in checkpoint_identity['receipt_file_sha256'])
                or any(type(checkpoint_identity[x]) is not int or checkpoint_identity[x] < 0
                    for x in ('optimizer_step', 'rollout_step'))):
            raise ValueError('Expected bounded verified checkpoint receipt identity')
        backend.check()
        progress = backend.initial_progress
        if (checkpoint_identity['optimizer_step'] != progress['optimizer_step']
                or checkpoint_identity['rollout_step'] != progress['completed_rollout_step']):
            raise ValueError('Checkpoint and live actor progress disagree')
        self.backend, self.bench = backend, benchmark_module
        self.checkpoint, self.selection = dict(checkpoint_identity), selected_rows
        self.max_seconds, self.clock = float(max_seconds), clock
        self.phases, self.manifest = {}, None
        self.finished = False

    def observe(self, phase, recorded, outputs):
        self.backend.check()
        if self.finished or phase not in PHASES or phase in self.phases or len(self.phases) != PHASES.index(phase):
            raise ValueError('Observer requires exactly one ordered warm pass per phase')
        if len(recorded) not in (3, 4) or len(outputs) != len(recorded):
            raise ValueError('Expected three or four complete original eight-row chunks')
        manifest = self.bench._request_manifest(recorded)
        if self.manifest is not None and manifest != self.manifest:
            raise RuntimeError('Original request manifest changed across phases')
        rows = []
        progress = self.backend.initial_progress
        for (chunk, request), output in zip(recorded, outputs):
            self.bench._check_output(output)
            if (type(chunk) is not int or not 0 <= chunk < 512
                    or len(request['prompts']) != 8 or len(request['images']) != 8
                    or request['max_new_tokens'] != 2048 or request['forced_prompt_length'] != 1024
                    or request['row_seeds'] is not None or request['return_logprobs'] is not True
                    or type(request['seed']) is not int or request['seed'] != progress['rollout_step'] * 1000 + chunk
                    or request.get('forbidden_tokens') not in (None, ())):
                raise ValueError('Requests differ from supported exact production chunk semantics')
            eos = request['eos_tokens'] or [self.backend.processor.tokenizer.eos_token_id]
            eos = tuple(int(token) for token in eos)
            for row_index in self.selection:
                if np.isin(output['completion_tokens'][row_index], eos).any():
                    raise ValueError('Original finalizer removes EOS from retained completion tokens')
                rows.append(dict(chunk_index=chunk, row_index=row_index, global_row=chunk * 8 + row_index,
                    seed=request['seed'], prompt=str(request['prompts'][row_index]),
                    image=copy.deepcopy(request['images'][row_index]),
                    prompt_tokens=_readonly(output['prompt_tokens'][row_index]),
                    tokens=_readonly(output['completion_tokens'][row_index]),
                    logps=_readonly(output['completion_logprobs'][row_index]),
                    terminated=bool(output['completion_terminated'][row_index]), eos_ids=eos,
                    raw_policy_is_sampling_law=(request['temperature'] == 1.0 and request['top_p'] in (None, 1.0)
                        and request['top_k'] is None and not request.get('forbidden_tokens'))))
        if len({item['global_row'] for item in rows}) != len(rows):
            raise ValueError('Duplicate original row indices')
        self.manifest = copy.deepcopy(manifest)
        self.phases[phase] = rows
        self.backend.check()

    def validate(self, benchmark_report):
        if self.finished or tuple(self.phases) != PHASES:
            raise ValueError('Validation requires all three observed phases exactly once')
        self.finished = True
        self.backend.check()
        if (benchmark_report.get('status') != 'completed'
                or benchmark_report.get('promotion') is not False
                or benchmark_report.get('receipt_file_sha256') != self.checkpoint['receipt_file_sha256']
                or benchmark_report.get('rollout_step') != self.backend.initial_progress['rollout_step']
                or benchmark_report.get('checkpoint', {}).get('step') != self.checkpoint['optimizer_step']
                or benchmark_report.get('checkpoint', {}).get('rollout_step') != self.checkpoint['rollout_step']
                or benchmark_report.get('request_manifest_sha256') != _sha(_canonical(self.manifest))):
            raise ValueError('Completed benchmark and exact observed inputs/receipt must match')
        report = dict(schema=1, report_only=True, promotion=False, acceptance_evaluated=False,
            status='running', checkpoint=self.checkpoint, provenance=self.backend.provenance,
            request_manifest_sha256=_sha(_canonical(self.manifest)), requests=self.manifest,
            selected_row_indices=list(self.selection), selected_original_rows=[x['global_row'] for x in self.phases['baseline_before']],
            expected_actor_calls=2 * len(self.phases['baseline_before']), completed_actor_calls=0,
            max_seconds_soft=self.max_seconds, full_prompt_width=1024, full_sequence_width=3072,
            logprob_kind='raw policy selected-token logps; not transformed sampling probabilities',
            score_order='per selected row: baseline_before then candidate; baseline_after is host repeat check only',
            scope_excludes=['full-vocabulary distributions', 'cache equality', 'gradient or optimizer update parity',
                'all-row acceptance', 'new sampling', 'reference KL model'], rows=[])
        start = self.clock()
        aggregates = {phase: [] for phase in ('baseline_before', 'candidate')}
        try:
            for original, candidate, repeated in zip(*(self.phases[phase] for phase in PHASES)):
                pairs = []
                for phase, row in (('baseline_before', original), ('candidate', candidate)):
                    self.backend.check()
                    if self.clock() - start >= self.max_seconds:
                        report['status'] = 'incomplete_soft_budget'
                        return report
                    scored = self.backend.score(row)
                    report['completed_actor_calls'] += 1
                    pair = dict(phase=phase, original_chunk_index=row['chunk_index'], row_index=row['row_index'],
                        original_global_row=row['global_row'], seed=row['seed'], completion_length=len(row['tokens']),
                        completion_terminated=row['terminated'], raw_policy_is_sampling_law=row['raw_policy_is_sampling_law'],
                        actor_vision_padding_target=scored['actor_vision_padding_target'], metrics=scored['metrics'])
                    report['rows'].append(pair)
                    aggregates[phase].append((row, scored))
                    pairs.append(scored)
                # Same-weight full-sequence actor forward on identical token histories should repeat;
                # differing histories are intentionally not compared token-by-token here.
                identical = (np.array_equal(original['prompt_tokens'], candidate['prompt_tokens'])
                    and np.array_equal(original['tokens'], candidate['tokens']))
                repeat = (original['terminated'] == repeated['terminated'] and
                    all(np.array_equal(original[name], repeated[name]) for name in ('prompt_tokens', 'tokens', 'logps')))
                report['rows'][-1]['same_history_as_baseline'] = identical
                report['rows'][-1]['actor_logps_exact_if_same_history'] = bool(np.array_equal(
                    pairs[0]['actor_logps'], pairs[1]['actor_logps'])) if identical else None
                report['rows'][-1]['baseline_after_host_repeat_exact'] = bool(repeat)
            report['aggregate'] = {}
            for phase, values in aggregates.items():
                report['aggregate'][phase] = self.backend.metrics.summarize_actor_behavior(
                    np.concatenate([s['actor_logps'] for _, s in values]),
                    np.concatenate([s['behavior'] for _, s in values]),
                    np.concatenate([s['completion_mask'] for _, s in values]),
                    input_tokens=np.concatenate([s['input_tokens'] for _, s in values]),
                    completion_tokens=[r['tokens'] for r, _ in values],
                    completion_logps=[r['logps'] for r, _ in values],
                    clip_epsilon_low=self.backend.config.clip_eps_low,
                    clip_epsilon_high=self.backend.config.clip_eps_high)
            report['status'] = 'completed_report_only'
            return report
        except Exception as error:
            report.update(status='failed', error_type=type(error).__name__)
            return report
        finally:
            report['elapsed_seconds'] = float(self.clock() - start)
            # Identity drift is fatal to the owning adapter, not a report-only failure.
            self.backend.check()
            self.phases.clear()
