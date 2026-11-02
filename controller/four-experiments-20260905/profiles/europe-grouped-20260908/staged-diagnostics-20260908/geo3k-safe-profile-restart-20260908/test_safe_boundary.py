"""Pure fixture/state-machine checks: no signals, network, TPU, or production IO."""
from copy import deepcopy
from dataclasses import replace
import json
import unittest

import safe_boundary as s

BOOT = '11111111-2222-3333-4444-555555555555'
REQUEST = s.Request(s.TOKEN, s.RESOURCE, s.TPU, s.ZONE, 'v6e-8', 80231, 226788, BOOT)


def receipt(step=24):
    sha = 'a' * 64
    return dict(schema=1, region='europe-west4', step=step, rollout_step=step // 4,
        sha256=sha, bytes=19000000000, checkpoint_commit_timestamp_nsecs=1700000000000000000,
        transport='huggingface', repo_id=s.REPO, revision='b' * 40,
        filename=f'production/checkpoint-{step:06d}-{sha}.tar')


def metadata(r):
    return dict(commit_timestamp_nsecs=r['checkpoint_commit_timestamp_nsecs'], custom_metadata=dict(
        qwen3vl_full_state_schema_version=1, total_updates=r['step'], optimizer_step=r['step'],
        rollout_step=r['rollout_step']))


def evidence(step=24):
    r = receipt(step)
    return s.CheckpointEvidence(r, deepcopy(r), s.REPO, r['revision'], r['filename'], True,
        r['bytes'], r['sha256'], f'{s.ROOT}/shared/fleet-production-{s.TOKEN}/{step}', metadata(r),
        r['sha256'], r['bytes'], 'c' * 64,
        frozenset({'model', 'optimizer', 'total_updates', 'rollout_step'}))


def log(r):
    lines = ['INFO:qwen3vl.grpo.runner:[resume] restored total_updates=20 rollout_step=5']
    for step in range(21, r['step'] + 1):
        rollout = (step + 3) // 4
        lines.append(f'INFO:qwen3vl.grpo.runner:[step {rollout}] optimizer_step={step} iteration=1/1 logical_prompt_chunk={(step - 1) % 4 + 1}/4')
    lines += ['DURABLE_CHECKPOINT=' + json.dumps(r),
        f"INFO:qwen3vl.grpo.runner:[step {r['rollout_step'] + 1}] rolling out 2560 completions",
        f"INFO:qwen3vl.grpo.runtime:[step {r['rollout_step'] + 1}] rollout chunk 1/320 done elapsed_sec=6.2"]
    return ('\n'.join(lines) + '\n').encode()


class FakeGuard:
    def __init__(self, ops, seconds):
        self.ops = ops
        self.deadline = ops.now + seconds
        self.armed = False
        self.resumed = False

    def start(self):
        self.ops.events.append('arm-independent-watchdog')
        self.armed = True
        self.ops.stopped = True
        self.ops.events.append('stop-exact-pid')
        if self.ops.fail_start:
            raise OSError('after stop')

    def assert_active(self):
        s.require(self.armed and self.ops.stopped and not self.resumed
                  and self.ops.now < self.deadline, 'Expired or no longer stopped')

    def resume(self):
        self.ops.events.append('resume-exact-pid')
        if self.ops.fail_resume:
            raise OSError('watchdog must remain armed')
        self.ops.stopped = False
        self.resumed = True
        self.armed = False
        return True


class FakeOps:
    ownership_fence = 'exclusive-current-claim-lock'

    def __init__(self, step=24):
        self.evidence = evidence(step)
        self.now = 0.0
        self.stopped = False
        self.events = []
        self.fail_start = self.fail_snapshot = self.fail_resume = self.expire = False
        self.mutation = {}
        self.before_mutation = {}
        self.guard = None

    def prepare_checkpoint(self, request):
        self.events.append('prepare-integrity-before-pause')
        return self.evidence

    def snapshot(self, request, evidence):
        self.events.append('frozen-snapshot' if self.stopped else 'live-snapshot')
        if self.stopped and self.fail_snapshot:
            raise OSError('bounded local read failed')
        if self.stopped and self.expire:
            # Simulate an independently resumed target while caller was stuck.
            self.now = self.guard.deadline
            self.stopped = False
        snap = s.Snapshot(s.TOKEN, s.RESOURCE, BOOT, 80231, 226788, self.ownership_fence,
            True, 1, 8, 1, (), 'T' if self.stopped else 'S', self.stopped, s.RUNNER_SHA,
            log(evidence.receipt), True, True, (8, 12345), evidence.local_metadata,
            evidence.local_manifest_sha256, evidence.receipt)
        return replace(snap, **(self.mutation if self.stopped else self.before_mutation))

    def make_guard(self, request, seconds):
        self.guard = FakeGuard(self, seconds)
        return self.guard


class ProofTests(unittest.TestCase):
    def test_valid24_is_observation_only_and_resumes(self):
        ops = FakeOps()
        result = s.audit_boundary(ops, REQUEST)
        self.assertEqual((result.step, result.rollout_step, result.next_rollout_recomputed_if_restarted), (24, 6, 7))
        self.assertTrue(result.observation_only)
        self.assertFalse(result.replacement_authorized)
        self.assertFalse(ops.stopped)
        self.assertEqual(ops.events, ['prepare-integrity-before-pause', 'live-snapshot',
            'arm-independent-watchdog', 'stop-exact-pid', 'frozen-snapshot', 'resume-exact-pid'])
        with self.assertRaises(s.Refused):
            ops.guard.assert_active()

    def test_later28_fullstate_boundary(self):
        result = s.audit_boundary(FakeOps(28), REQUEST)
        self.assertEqual((result.step, result.rollout_step, result.next_rollout_recomputed_if_restarted), (28, 7, 8))

    def test_invalid_checkpoint_preconditions_never_pause(self):
        cases = [dict(hf_private=False), dict(hf_revision='d' * 40), dict(hf_lfs_sha256='d' * 64),
            dict(hf_size=1), dict(hf_filename='wrong'), dict(local_archive_sha256='d' * 64),
            dict(local_archive_bytes=1), dict(local_manifest_sha256=''), dict(local_path='/tmp/wrong'),
            dict(state_families=frozenset({'model'})), dict(retained_receipt=receipt(28)),
            dict(local_metadata={'custom_metadata': {}})]
        for change in cases:
            with self.subTest(change=change):
                ops = FakeOps()
                ops.evidence = replace(ops.evidence, **change)
                with self.assertRaises(s.Refused):
                    s.audit_boundary(ops, REQUEST)
                self.assertIsNone(ops.guard)

    def test_receipt_requires24_or_later_per4(self):
        for step in (0, 20, 22, 25, 252):
            with self.subTest(step=step), self.assertRaises(s.Refused):
                s.audit_boundary(FakeOps(step), REQUEST)

    def test_misaligned_rollout_or_unpinned_receipt(self):
        for change in ({'rollout_step': 5}, {'revision': 'main'}, {'region': 'us-east5'},
                       {'secret': 'unrecognized'}, {'schema': True}):
            with self.subTest(change=change):
                ops = FakeOps()
                bad = dict(ops.evidence.receipt, **change)
                ops.evidence = replace(ops.evidence, receipt=bad, retained_receipt=bad)
                with self.assertRaises(s.Refused):
                    s.audit_boundary(ops, REQUEST)
                self.assertIsNone(ops.guard)

    def test_frozen_identity_or_integrity_changes_always_resume(self):
        cases = [dict(pid=80232), dict(start_ticks=226789), dict(boot_id='changed'), dict(token='changed'),
            dict(ownership_fence='lost'), dict(claim_current=False), dict(workers=2), dict(chips=4),
            dict(trainer_count=2), dict(foreign_device_pids=(55,)), dict(process_state='S'),
            dict(all_threads_stopped=False), dict(runner_sha256='d' * 64), dict(log_complete=False),
            dict(log_bound_to_process=False), dict(log_identity=(8, 12346)),
            dict(checkpoint_manifest_sha256='d' * 64), dict(checkpoint_metadata={}),
            dict(latest_durable_receipt=receipt(28))]
        for mutation in cases:
            with self.subTest(mutation=mutation):
                ops = FakeOps()
                ops.mutation = mutation
                with self.assertRaises(s.Refused):
                    s.audit_boundary(ops, REQUEST)
                self.assertFalse(ops.stopped)
                self.assertTrue(ops.guard.resumed)

    def test_already_stopped_refuses_before_guard(self):
        ops = FakeOps()
        ops.before_mutation = {'process_state': 'T', 'all_threads_stopped': True}
        with self.assertRaises(s.Refused):
            s.audit_boundary(ops, REQUEST)
        self.assertIsNone(ops.guard)

    def test_every_start_snapshot_and_expiry_error_resumes(self):
        for flag in ('fail_start', 'fail_snapshot', 'expire'):
            with self.subTest(flag=flag):
                ops = FakeOps()
                setattr(ops, flag, True)
                with self.assertRaises((OSError, s.Refused)):
                    s.audit_boundary(ops, REQUEST)
                self.assertFalse(ops.stopped)
                self.assertTrue(ops.guard.resumed)

    def test_resume_failure_retains_watchdog_and_returns_no_success(self):
        ops = FakeOps()
        ops.fail_resume = True
        with self.assertRaises(OSError):
            s.audit_boundary(ops, REQUEST)
        self.assertTrue(ops.guard.armed)
        self.assertFalse(ops.guard.resumed)

    def test_no_unbounded_pause(self):
        for seconds in (0, -1, 5.01, float('inf'), float('nan')):
            with self.subTest(seconds=seconds), self.assertRaises(s.Refused):
                s.audit_boundary(FakeOps(), REQUEST, freeze_seconds=seconds)

    def test_live_chunk_is_not_sufficient_after_drain(self):
        ops = FakeOps()
        # No optimizer25 line yet: drain alone proves it may already be queued.
        ops.mutation = {'log_bytes': log(ops.evidence.receipt) +
            b'INFO:qwen3vl.grpo.runner:[step 7] before rollout drain proc=0/1\n'}
        with self.assertRaisesRegex(s.Refused, 'pre-optimizer'):
            s.audit_boundary(ops, REQUEST)
        self.assertTrue(ops.guard.resumed)

    def grouped_log(self, records):
        base = log(receipt()).splitlines()
        return b'\n'.join(base[:-1] + [
            ('GEO3K_GROUPED_PRODUCTION=' + json.dumps(record)).encode()
            for record in records]) + b'\n'

    def progress(self, chunks=4, width=32, **changes):
        return dict(dict(rollout_step=7, chunks_done=chunks, num_splits=320,
                         decode_batch_size=width, elapsed_sec=12.5), **changes)

    def test_exact_grouped16_and32_progress_proves_and_resumes(self):
        for width in (16, 32):
            with self.subTest(width=width):
                stride = width // 8
                ops = FakeOps()
                ops.mutation = {'log_bytes': self.grouped_log([
                    self.progress(stride, width), self.progress(2 * stride, width)])}
                result = s.audit_boundary(ops, REQUEST)
                self.assertEqual(result.next_rollout_recomputed_if_restarted, 7)
                self.assertFalse(result.replacement_authorized)
                self.assertTrue(ops.guard.resumed)

    def test_grouped_progress_refuses_schema_shape_and_sequence_drift(self):
        bad_records = [
            [self.progress(chunks=8)], [self.progress(chunks=324)],
            [self.progress(width=8)], [self.progress(num_splits=512)],
            [self.progress(rollout_step=True)], [self.progress(chunks_done=True)],
            [self.progress(elapsed_sec=float('nan'))], [self.progress(elapsed_sec=-1)],
            [self.progress(elapsed_sec=True)], [self.progress(token=s.TOKEN)],
            [self.progress(rollout_step=8)], [self.progress(rollout_step=6)],
            [self.progress(), self.progress()],
            [self.progress(), self.progress(chunks=6, width=16)],
            [self.progress(), self.progress(chunks=12)],
        ]
        for records in bad_records:
            with self.subTest(records=records):
                ops = FakeOps()
                ops.mutation = {'log_bytes': self.grouped_log(records)}
                with self.assertRaises(s.Refused):
                    s.audit_boundary(ops, REQUEST)
                self.assertTrue(ops.guard.resumed)

    def test_grouped_progress_rejects_drain_mixing_malformed_and_duplicate_fields(self):
        grouped = self.grouped_log([self.progress()])
        variants = [
            grouped + b'[step 7] before rollout drain proc=0/1\n',
            grouped + b'[step 7] rollout chunk 8/320 done elapsed_sec=1.0\n',
            grouped.replace(b'GEO3K_GROUPED_PRODUCTION=', b'GEO3K_GROUPED_PRODUCTION={bad'),
            grouped.replace(b'"rollout_step": 7', b'"rollout_step": 7, "rollout_step": 7'),
        ]
        for variant in variants:
            with self.subTest(variant=variant[-180:]):
                ops = FakeOps()
                ops.mutation = {'log_bytes': variant}
                with self.assertRaises(s.Refused):
                    s.audit_boundary(ops, REQUEST)
                self.assertTrue(ops.guard.resumed)

    def test_unsafe_log_variants_fail_and_resume(self):
        base = log(receipt())
        variants = [base[:-1], b'\xff\n', b'', b'\n' * (s.MAX_LOG_BYTES + 1),
            base + b'[step 7] optimizer_step=25 iteration=1/1 logical_prompt_chunk=1/4\n',
            base + b'[step 8] rolling out 2560 completions\n',
            base + b'FloatingPointError: failed before optimizer step 25\n',
            base.replace(b'optimizer_step=23 ', b'optimizer_step=22 '),
            base.replace(b'iteration=1/1', b'iteration=1/2'),
            base.replace(b'[resume] restored total_updates=20', b'[resume] restored total_updates=0'),
            base.replace(b'DURABLE_CHECKPOINT=', b'NOT_A_RECEIPT='),
            base.replace(b'rollout chunk 1/320 done', b'rollout chunk 1/320 starting'),
            base + b'DURABLE_CHECKPOINT={bad json}\n']
        for index, badlog in enumerate(variants):
            with self.subTest(index=index):
                ops = FakeOps()
                ops.mutation = {'log_bytes': badlog}
                with self.assertRaises(s.Refused):
                    s.audit_boundary(ops, REQUEST)
                self.assertTrue(ops.guard.resumed)


if __name__ == '__main__':
    unittest.main()
