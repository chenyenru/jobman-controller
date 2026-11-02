"""STAGED opt-in first-rollout mesh/actor diagnostics; never promotes a variant.

Install before runner.main only after adapter verifies the local full checkpoint.
One create-once intent/report directory per reviewed attempt prevents silent probe
replay. Wrappers observe actual restore/sync events. All failures propagate;
only fully checked baseline continuation restores wrappers and calls production.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import threading

import actor_validation as av

TRACKING_SHA256 = 'f8e00f22d2f3d60d3c473379aae670bbc6e39e684d2c842fa151691267e372a4'


def _local_ext4(path):
    path = Path(path).absolute()
    selected = None
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        before, after = line.split(' - ', 1)
        mount = Path(re.sub(r'\\([0-7]{3})', lambda match: chr(int(match[1], 8)), before.split()[4]))
        if path == mount or mount in path.parents:
            if selected is None or len(mount.parts) > len(selected[0].parts):
                selected = (mount, after.split()[0])
    if selected is None or selected[1] != 'ext4':
        raise ValueError('Probe receipt/artifacts must be on verified same-VM ext4')
    if any(item.is_symlink() for item in (path, *path.parents)):
        raise ValueError('Probe paths cannot contain symlinks')
    return path


def _write_once(path, value):
    payload = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode() + b'\n'
    if len(payload) > 4 * 1024 * 1024:
        raise ValueError('Bounded report exceeds4MiB')
    path = _local_ext4(path)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        parent = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
    except BaseException:
        # Preserve even an incomplete create-once artifact; never silently retry.
        raise


def _checked_original(module, name, function):
    if (not inspect.isfunction(function) or function.__name__ != name
            or hasattr(function, '__wrapped__')
            or Path(function.__code__.co_filename).resolve() != Path(module.__file__).resolve()
            or function.__globals__ is not vars(module)):
        raise ValueError('Expected unwrapped source function: ' + name)
    return function


def _original(module, name):
    return _checked_original(module, name, getattr(module, name))


def _restore_target(tracking_module, restore_delegate):
    if restore_delegate is None:
        return _original(tracking_module, 'restore_full_state'), None
    if (not inspect.isfunction(restore_delegate) or restore_delegate.__name__ != 'restore_checked'
            or hasattr(restore_delegate, '__wrapped__') or restore_delegate.__closure__ is not None
            or tracking_module.restore_full_state is not restore_delegate
            or restore_delegate.__globals__.get('tracking') is not tracking_module):
        raise ValueError('Explicit restore delegate must be the installed entry restore_checked function')
    underlying = restore_delegate.__globals__.get('restore')
    _checked_original(tracking_module, 'restore_full_state', underlying)
    return restore_delegate, underlying


class _FailStopDeadline:
    """Only this process, only the armed pre-update probe, under one lock.

    os._exit deliberately prevents fallback after deadline: JAX cannot be safely
    interrupted and then assumed drained. Accepted expiry does not resume training.
    Timer scheduling is best effort, not an OS hard realtime guarantee.
    """
    def __init__(self, seconds, path):
        self.lock, self.active = threading.Lock(), True
        self.path = path
        self.timer = threading.Timer(seconds, self._expire)
        self.timer.daemon = True
        self.timer.start()

    def _expire(self):
        with self.lock:
            if not self.active:
                return
            self.active = False
            # The create-once intent already records the deadline. Do not put
            # blocking disk I/O between deadline acceptance and process exit.
            os._exit(124)

    def close(self):
        with self.lock:
            self.active = False
            self.timer.cancel()
        self.timer.join()


def install(*, runtime_module, tracking_module, rollout_module, model_module,
            sampler_module, variant_module, builder_module, diagnostics_module,
            data_module, training_module, runner_module, utils_module, metrics_module,
            benchmark_module, lifecycle_module, kv_module, claim_token,
            receipt_path, receipt_file_sha256, restore_directory, report_directory,
            wall_seconds=2700, actor_soft_seconds=1200, selected_rows=(0, 7),
            chunk_count=4, repeats=3, jax_module=None, nnx_module=None,
            restore_delegate=None, expected_restore=(24, 6)):
    """Install one first-rollout probe; returns its explicit local handle.

    Call only before runner.main and before any competing rollout benchmark
    installation. The launcher must omit kv_tuning.install and grouped_tuning.
    This does not change their flags or loaded helper functions.
    """
    if (type(wall_seconds) is not int or not 1800 <= wall_seconds <= 3600
            or not 0 < actor_soft_seconds <= 1800 or actor_soft_seconds >= wall_seconds
            or not re.fullmatch('[0-9a-f]{32}', claim_token)
            or chunk_count not in (3,4) or repeats not in (2,3)):
        raise ValueError('Invalid bounded probe configuration')
    av._pin(runtime_module, 'runtime')
    if av._source_hash(tracking_module) != TRACKING_SHA256:
        raise ValueError('Tracking source hash differs')
    if kv_module.FAST_PATH is not False or variant_module._ACTIVE is not None:
        raise ValueError('Probe requires original KV baseline and inactive variant bindings')
    if (type(expected_restore) is not tuple or len(expected_restore) != 2
            or any(type(value) is not int for value in expected_restore)
            or expected_restore[0] not in range(24,249,4) or expected_restore[1] != expected_restore[0]//4):
        raise ValueError('Expected restore must be an explicit full-state cadence pair')
    restore_target, restore_underlying = _restore_target(tracking_module, restore_delegate)
    originals = dict(factory=_original(runtime_module, 'build_rollout_engine'),
        generate=_original(runtime_module, 'generate_in_chunks'), restore=restore_target)
    receipt_path = _local_ext4(receipt_path)
    restore_directory = _local_ext4(restore_directory)
    directory = _local_ext4(report_directory)
    if not directory.parent.is_dir() or directory.exists():
        raise ValueError('Use a new probe directory under an existing private local parent')
    # Exact immutable receipt verification precedes hook installation and timer.
    with receipt_path.open('rb') as stream:
        receipt_bytes = stream.read(65537)
    if len(receipt_bytes) > 65536 or hashlib.sha256(receipt_bytes).hexdigest() != receipt_file_sha256:
        raise ValueError('Exact restored receipt SHA differs')
    raw_receipt = json.loads(receipt_bytes)
    receipt = benchmark_module._receipt(receipt_path, receipt_file_sha256, raw_receipt['rollout_step'] + 1)
    if (receipt['step'], receipt['rollout_step']) != expected_restore:
        raise ValueError('The receipt differs from the explicitly expected restore pair')
    directory.mkdir(mode=0o700)
    _write_once(directory/'probe-intent.json', dict(schema=1, claim_token=claim_token,
        receipt_file_sha256=receipt_file_sha256, checkpoint=receipt, wall_seconds=wall_seconds,
        actor_soft_seconds=actor_soft_seconds, chunk_count=chunk_count, repeats=repeats,
        selected_rows=list(selected_rows), expected_restore=list(expected_restore),
        restore_delegate_preserved=restore_delegate is not None, promotion=False, helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    if jax_module is None:
        import jax as jax_module
    if nnx_module is None:
        from flax import nnx as nnx_module
    options = locals().copy()
    return _InstalledProbe(options, originals)


class _InstalledProbe:
    def __init__(self, options, originals):
        self.o, self.originals = options, originals
        self.runtime, self.tracking = options['runtime_module'], options['tracking_module']
        self.jax, self.nnx = options['jax_module'], options['nnx_module']
        self.owner = threading.get_ident()
        self.captured = None
        self.restored = None
        self.synced = False
        self.fence = False
        self.current_step = None
        self.started = False
        self.closed = False
        self.failed = False
        self.sync_original = None
        self.sync_previous_instance = None
        self.sync_had_instance = False
        self.runtime.build_rollout_engine = self._factory_wrapper = self._factory
        self.runtime.generate_in_chunks = self._generate_wrapper = self._generate
        self.tracking.restore_full_state = self._restore_wrapper = self._restore

    def _check_thread(self):
        if threading.get_ident() != self.owner or self.failed or self.closed:
            raise RuntimeError('Probe thread or lifecycle is invalid')

    def _factory(self, config, *, model, model_config, model_directory, actor_mesh, processor):
        self._check_thread()
        if self.captured is not None:
            raise RuntimeError('Only one original rollout factory event is supported')
        result = self.originals['factory'](config, model=model, model_config=model_config,
            model_directory=model_directory, actor_mesh=actor_mesh, processor=processor)
        rollout = result[0]
        self.captured = dict(config=config, actor=model, model_config=model_config,
            actor_mesh=actor_mesh, processor=processor, rollout=rollout)
        # Do not retain result[1]: runner intentionally drops this stale merged model.
        self.sync_original = rollout.sync_from_actor
        self.sync_had_instance = 'sync_from_actor' in vars(rollout)
        self.sync_previous_instance = vars(rollout).get('sync_from_actor')
        self._sync_wrapper = self._sync
        rollout.sync_from_actor = self._sync_wrapper
        return result

    def _check_restore_target(self):
        delegate = self.o['restore_delegate']
        if delegate is not None:
            if (delegate.__globals__.get('restore') is not self.o['restore_underlying']
                    or delegate.__globals__.get('tracking') is not self.tracking):
                raise RuntimeError('The preserved entry restorer binding changed')
            _checked_original(self.tracking, 'restore_full_state', self.o['restore_underlying'])

    def _restore(self, directory, step, model, optimizer, *, optimizer_updates_per_rollout):
        self._check_thread()
        self._check_restore_target()
        if (self.captured is None or self.restored is not None or model is not self.captured['actor']
                or Path(directory).resolve() != self.o['restore_directory'].resolve()
                or step != self.o['receipt']['step'] or optimizer_updates_per_rollout != 4):
            raise RuntimeError('Restore does not match exact captured actor, local path or full receipt')
        result = self.originals['restore'](directory, step, model, optimizer,
            optimizer_updates_per_rollout=optimizer_updates_per_rollout)
        self._check_restore_target()
        if (self.runtime.generate_in_chunks is not self._generate_wrapper
                or self.tracking.restore_full_state is not self._restore_wrapper):
            raise RuntimeError('Entry restore installed a competing training wrapper')
        if result != (self.o['receipt']['step'], self.o['receipt']['rollout_step']):
            raise RuntimeError('Observed restore counters differ from verified receipt')
        self.restored = tuple(result)
        return result

    def _sync(self, actor_params):
        self._check_thread()
        if self.restored is None or self.synced:
            raise RuntimeError('Expected one actor sync after the exact full restore')
        expected = self.jax.tree.leaves(self.nnx.state(self.captured['actor'], self.nnx.Param))
        supplied = self.jax.tree.leaves(actor_params)
        if tuple(map(id, supplied)) != tuple(map(id, expected)):
            raise RuntimeError('Rollout sync did not receive the captured restored actor params')
        result = self.sync_original(actor_params)
        self.runtime.block_until_ready(self.captured['rollout'].parameter_state())
        self.synced = True
        return result

    def progress(self):
        self._check_thread()
        if self.restored is None:
            raise RuntimeError('No observed full restore')
        return dict(optimizer_step=self.restored[0], completed_rollout_step=self.restored[1],
            rollout_step=self.current_step, restored_actor_synced=self.synced,
            pre_update_fence_active=self.fence)

    def _restore_wrappers(self):
        self._check_restore_target()
        expected = ((self.runtime, 'build_rollout_engine', self._factory_wrapper, self.originals['factory']),
            (self.runtime, 'generate_in_chunks', self._generate_wrapper, self.originals['generate']),
            (self.tracking, 'restore_full_state', self._restore_wrapper, self.originals['restore']))
        for owner, name, wrapper, _ in expected:
            if getattr(owner, name) is not wrapper:
                raise RuntimeError('An installed probe wrapper was replaced')
        rollout = self.captured['rollout']
        if rollout.sync_from_actor is not self._sync_wrapper:
            raise RuntimeError('The observed actor sync wrapper was replaced')
        for owner, name, _, original in expected:
            setattr(owner, name, original)
        if self.sync_had_instance:
            rollout.sync_from_actor = self.sync_previous_instance
        else:
            del rollout.sync_from_actor
        self.closed = True
        self.sync_original = self.sync_previous_instance = None
        self.captured = None

    def _generate(self, rollout, prompt_texts, images, rollout_config, num_splits, step, host_config=None):
        self._check_thread()
        if (self.started or not self.synced or self.restored is None
                or rollout is not self.captured['rollout'] or step != self.restored[1]+1
                or rollout_config.seed != step or host_config is not self.captured['config']):
            raise RuntimeError('Probe requires the first original production rollout after observed restore/sync')
        self.started, self.fence, self.current_step = True, True, step
        o = self.o
        deadline = _FailStopDeadline(o['wall_seconds'], o['directory']/'timeout.json')
        try:
            backend = av.CanonicalActorBackend(**{key:self.captured[key] for key in
                ('actor','actor_mesh','processor','model_config','config')},
                **{key:o[key] for key in ('data_module','training_module','runner_module','runtime_module',
                    'utils_module','model_module','variant_module','metrics_module','jax_module','nnx_module')},
                progress_getter=self.progress)
            session = av.ActorValidationSession(backend, benchmark_module=o['benchmark_module'],
                checkpoint_identity=dict(receipt_file_sha256=o['receipt_file_sha256'],
                    optimizer_step=self.restored[0],rollout_step=self.restored[1]),
                selected_rows=o['selected_rows'],max_seconds=o['actor_soft_seconds'])
            report = o['benchmark_module'].run_benchmark(rollout,prompt_texts,images,rollout_config,num_splits,step,
                **{key:o[key] for key in ('claim_token','receipt_path','receipt_file_sha256','runtime_module',
                    'rollout_module','model_module','sampler_module','variant_module','builder_module',
                    'diagnostics_module','kv_module','chunk_count','repeats','lifecycle_module')},
                report_path=o['directory']/'mesh-benchmark.json',observer=session.observe)
            if (report.get('status') != 'completed' or report.get('source_originals_unchanged') is not True
                    or o['variant_module']._ACTIVE is not None or o['kv_module'].FAST_PATH is not False
                    or report.get('clone_disposal') != dict(disposed_variants=2,cleared_clone_jit_caches=4,
                        source_sampler_unchanged=True,device_drain_completed=True)):
                raise RuntimeError('Benchmark did not return a drained original baseline')
            baseline_rows = [row for row in report['rows'] if row['phase'] in ('baseline_before','baseline_after')]
            if not baseline_rows or any(row['self_repeat']['exact'] is not True
                    or row['diagnostics']['exact_output_fingerprint_matches'] is not True for row in baseline_rows):
                raise RuntimeError('Baseline rollout repeats are not exact')
            actor_report = session.validate(report)
            _write_once(o['directory']/'actor-consistency.json',actor_report)
            baseline = actor_report.get('aggregate',{}).get('baseline_before',{})
            if (actor_report.get('status') != 'completed_report_only' or baseline.get('status') != 'finite'
                    or baseline.get('completion_token_count',0) <= 0
                    or baseline.get('nonfinite_ignored_token_count') != 0):
                raise RuntimeError('Unchanged baseline actor consistency is incomplete or nonfinite')
            backend.check()
            _write_once(o['directory']/'baseline-continuation.json',dict(status='verified_original_baseline',
                rollout_step=step,optimizer_step=self.restored[0],promotion=False,
                receipt_file_sha256=o['receipt_file_sha256'],numerical_acceptance='not evaluated',
                candidate_used_for_training=False,production_started=False))
            self._restore_wrappers()
        except BaseException as error:
            self.failed = True
            try:
                _write_once(o['directory']/'failure.json',dict(status='probe_failed_closed',
                    error_type=type(error).__name__,production_started=False,restart_requires_reconciliation=True))
            finally:
                # Do not expose usable production wrappers after failure.
                raise
        finally:
            deadline.close()
            self.fence = False
        # Timer is disarmed, original functions restored, clones disposed, actor
        # arrays/source sampler JITs unchanged. Only now may production generate.
        return self.originals['generate'](rollout,prompt_texts,images,rollout_config,num_splits,step,host_config)
