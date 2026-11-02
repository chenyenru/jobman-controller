"""Staged in-lease checkpointed stop flow, with no replacement authority.

Snapshot proof is consumed during the same live pause; no reusable stop permit
is returned. Production AdapterOps/intent persistence/device-idle checks are not
implemented here. The unchanged observation-only originals remain separate.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Protocol

from boundary_proof import CheckpointEvidence, MAX_PAUSE_SECONDS, Request, Snapshot, prove_log, require
from pidfd_commit import CommitUnknown, IntentBinding, PidfdCommit, digest, hex_digest


class CommitAdapterOps(Protocol):
    """Caller owns the unchanged fleet fence and verified immutable intent.

    verify_intent must validate binding against exact persisted intent fields,
    expiry, current claim/resource generation, checkpoint receipt and owner.
    prepare_checkpoint performs all expensive integrity/durability work before
    pause. The controller intent must already be STOP_REQUESTED before this
    helper starts. persist_stop_requested writes only a same-VM create-once
    fsynced local commit-attempt record, preserving that controller intent digest.
    It returns its matching identity/digest while the guardian remains armed.
    After start, verify_intent and snapshot perform bounded local reads only;
    no network/DB/cloud operation may run during a frozen lease. No transport,
    signal, launch, claim release or device mutation belongs in these methods.
    """
    ownership_fence: str
    def verify_intent(self, request: Request, binding: IntentBinding): ...
    def prepare_checkpoint(self, request: Request) -> CheckpointEvidence: ...
    def snapshot(self, request: Request, evidence: CheckpointEvidence) -> Snapshot: ...
    def make_commit_guard(self, request: Request, binding: IntentBinding, seconds: float) -> PidfdCommit: ...
    def persist_stop_requested(self, request: Request, binding: IntentBinding, proof: dict) -> dict: ...


@dataclass(frozen=True)
class CheckpointedStopResult:
    request_id: str
    intent_sha256: str
    claim: str
    checkpoint_step: int
    checkpoint_rollout_step: int
    frozen_proof_sha256: str
    guardian_outcome: dict
    replacement_authorized: bool = False


def commit_boundary(ops: CommitAdapterOps, request: Request, binding: IntentBinding, *, freeze_seconds=3.0):
    """Commit exact owner termination only while this same frozen proof is active."""
    request.validate()
    binding.validate()
    require(type(freeze_seconds) in (float, int) and 0 < freeze_seconds <= MAX_PAUSE_SECONDS,
            'Pause budget must be positive and at most five seconds')
    ops.verify_intent(request, binding)
    evidence = ops.prepare_checkpoint(request)
    evidence.validate(request)
    require(binding.checkpoint_step == evidence.receipt['step'] and
            binding.checkpoint_receipt_sha256 == digest(evidence.receipt),
            'Immutable intent targets a different full-state receipt')
    fence = ops.ownership_fence
    before = ops.snapshot(request, evidence)
    before.validate_identity(request, evidence, fence, frozen=False)
    guard = ops.make_commit_guard(request, binding, float(freeze_seconds))
    try:
        guard.start()
        guard.assert_active()
        stopped = ops.snapshot(request, evidence)
        guard.assert_active()
        stopped.validate_identity(request, evidence, fence, frozen=True)
        require(stopped.log_complete is True and stopped.log_identity == before.log_identity,
                'Complete current-process log provenance changed during pause')
        next_rollout = prove_log(stopped.log_bytes, request, evidence.receipt)
        proof = {
            'schema': 1, 'request_id': binding.request_id, 'intent_sha256': binding.intent_sha256,
            'guard_nonce': guard.nonce, 'checkpoint_receipt_sha256': digest(evidence.receipt),
            'checkpoint_step': evidence.receipt['step'], 'checkpoint_rollout_step': evidence.receipt['rollout_step'],
            'next_rollout': next_rollout, 'frozen_log_sha256': hashlib.sha256(stopped.log_bytes).hexdigest(),
            'log_identity': list(stopped.log_identity), 'checkpoint_manifest_sha256': evidence.local_manifest_sha256,
            'ownership_fence': fence,
            'owner': {name: getattr(request, name) for name in
                      ('token', 'resource', 'pid', 'start_ticks', 'boot_id')},
        }
        proof_sha = digest(proof)
        guard.assert_active()
        # If this fsync stalls, the independent guardian resumes at its original
        # deadline. This phase record alone is never positive stop evidence.
        record = ops.persist_stop_requested(request, binding, dict(proof, proof_sha256=proof_sha))
        require(isinstance(record, dict) and set(record) == {
            'request_id', 'intent_sha256', 'proof_sha256', 'guard_nonce', 'commit_record_sha256'},
            'Unsupported durable commit-attempt record')
        require((record['request_id'], record['intent_sha256'], record['proof_sha256'], record['guard_nonce']) ==
                (binding.request_id, binding.intent_sha256, proof_sha, guard.nonce)
                and hex_digest(record['commit_record_sha256']), 'Commit-attempt identity mismatch')
        guard.assert_active()
        ops.verify_intent(request, binding)
        current = ops.snapshot(request, evidence)
        guard.assert_active()
        current.validate_identity(request, evidence, fence, frozen=True)
        require(current.log_complete is True and current.log_identity == stopped.log_identity
                and current.log_bytes == stopped.log_bytes,
                'Frozen evidence changed while persisting commit intent')
        require(prove_log(current.log_bytes, request, evidence.receipt) == next_rollout,
                'Boundary changed after durable commit request')
        result = guard.commit_checkpointed_stop(proof_sha256=proof_sha,
            commit_record_sha256=record['commit_record_sha256'])
        require(result.get('state') == 'STOPPED_VERIFIED' and result.get('pidfd_exit_ready') is True
                and result.get('kill_accepted') is True,
                'No positive exact-owner stop evidence')
        return CheckpointedStopResult(binding.request_id, binding.intent_sha256, request.token,
            evidence.receipt['step'], evidence.receipt['rollout_step'], proof_sha, result)
    except BaseException as error:
        if guard.commit_sent and not isinstance(error, CommitUnknown):
            raise CommitUnknown('Commit command may have been delivered; retain claim and reconcile exact owner') from error
        raise
    finally:
        # Only the guardian may resume, and never after it accepts the fatal kill.
        # Sending/losing a commit command is not canceled by this cleanup.
        guard.close()
