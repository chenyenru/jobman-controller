"""Staged exact-owner checkpointed stop; no CLI, restart, or cloud operations.

Only the independent guardian sends process signals. No commit => resume by the
original lease. A valid commit requests one exact-pidfd SIGKILL before expiry;
after kernel acceptance there is never SIGCONT, even if exit remains uncertain.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import secrets
import select
import signal
import socket
import time

from boundary_proof import Refused, require
from process_identity import checked_identity, process_identity, require_single_os_thread

MAX_PACKET = 4096
MAX_THREADS = 4096
MAX_PAUSE_SECONDS = 5.0


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def hex_digest(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def frozen_threads(request, *, deadline):
    """Read only bounded local proc metadata, after the adapter's frozen proof."""
    def within_lease():
        require(time.monotonic() < deadline, 'Frozen thread verification exhausted its lease')
    within_lease()
    names = []
    with os.scandir(f'/proc/{request.pid}/task') as entries:
        for entry in entries:
            within_lease()
            names.append(entry.name)
            require(len(names) <= MAX_THREADS, 'Too many threads for bounded frozen verification')
    require(names and str(request.pid) in names, 'Exact process main thread is absent')
    for name in names:
        within_lease()
        require(name.isdigit(), 'Unexpected proc task identity')
        path = Path(f'/proc/{request.pid}/task/{name}/stat')
        with path.open('rb') as stream:
            raw = stream.read(4097)
        within_lease()
        require(len(raw) <= 4096, 'Unexpectedly large task stat')
        fields = raw[raw.rfind(b')') + 2:].split()
        require(fields and fields[0] == b'T', 'A target thread is running or traced')
    return True


@dataclass(frozen=True)
class IntentBinding:
    request_id: str
    intent_sha256: str
    checkpoint_receipt_sha256: str
    checkpoint_step: int
    expires_unix_seconds: float

    def validate(self):
        require(isinstance(self.request_id, str) and re.fullmatch('[0-9a-f]{32}', self.request_id),
                'Invalid immutable request ID')
        require(hex_digest(self.intent_sha256) and hex_digest(self.checkpoint_receipt_sha256),
                'Missing exact intent/checkpoint identity')
        require(type(self.expires_unix_seconds) in (float, int) and math.isfinite(self.expires_unix_seconds)
                and self.expires_unix_seconds > time.time(), 'Immutable intent is already expired')
        require(type(self.checkpoint_step) is int and self.checkpoint_step >= 24 and self.checkpoint_step % 4 == 0,
                'Checkpointed commit requires a completed update24-or-later boundary')


class CommitUnknown(Refused):
    """No replacement authority: reconcile exact owner, intent and device state."""


class PidfdCommit:
    def __init__(self, request, binding, outcome_path, *, seconds=3.0,
                 minimum_commit_remaining=0.1, _identity_checker=None, _frozen_checker=None):
        require(type(seconds) in (float, int) and math.isfinite(seconds) and 0 < seconds <= MAX_PAUSE_SECONDS,
                'Pause budget must be positive and at most five seconds')
        require(type(minimum_commit_remaining) in (float, int) and
                0.05 <= minimum_commit_remaining < seconds, 'Invalid commit safety margin')
        binding.validate()
        self.request, self.binding = request, binding
        self.seconds, self.minimum_commit_remaining = float(seconds), float(minimum_commit_remaining)
        self.outcome_path = Path(outcome_path)
        self.identity_checker = checked_identity if _identity_checker is None else _identity_checker
        self.frozen_checker = frozen_threads if _frozen_checker is None else _frozen_checker
        self.pidfd = self.channel = self.child = self.outcome_fd = None
        self.deadline = 0.0
        self.started = self.commit_sent = self.closed = False
        self.outcome = None
        self.nonce = secrets.token_hex(16)
        self.key = secrets.token_bytes(32)
        self.scope = dict(asdict(binding), nonce=self.nonce,
            owner={name: getattr(request, name) for name in
                   ('token', 'resource', 'pid', 'start_ticks', 'boot_id')})

    def _exit_ready(self):
        return self.pidfd is not None and bool(select.select([self.pidfd], [], [], 0)[0])

    def _send(self, body):
        payload = canonical(body)
        frame = canonical({'body': body, 'mac': hmac.new(self.key, payload, hashlib.sha256).hexdigest()})
        require(len(frame) <= MAX_PACKET, 'Commit packet exceeds bounded atomic frame')
        self.channel.send(frame)

    def _receive(self, until):
        while time.monotonic() < until:
            ready = select.select([self.channel], [], [], max(0, until - time.monotonic()))[0]
            if not ready:
                break
            raw, _, flags, _ = self.channel.recvmsg(MAX_PACKET)
            if not raw:
                raise CommitUnknown('Guardian connection ended without a verified outcome')
            require(not flags & socket.MSG_TRUNC, 'Truncated guardian response')
            result = json.loads(raw)
            if result.get('state') == 'PAUSED':
                require(result.get('nonce') == self.nonce, 'Guardian pause identity differs')
                return result
            require(result.get('scope') == self.scope, 'Guardian outcome identity differs')
            self.outcome = result
            return result
        raise CommitUnknown('Guardian response timed out; no replacement is authorized')

    def start(self):
        require(not self.started, 'Commit guard is single use')
        require_single_os_thread()
        require(self.identity_checker(self.request) not in ('T', 't'), 'Owner was already stopped')
        self.started = True
        self.pidfd = os.pidfd_open(self.request.pid)
        require(self.identity_checker(self.request) not in ('T', 't') and not self._exit_ready(),
                'Owner changed before guardian creation')
        self.outcome_fd = os.open(self.outcome_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        # Make the create-once directory entry durable BEFORE pausing.
        directory_fd = os.open(self.outcome_path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        parent.setblocking(False)
        child.setblocking(False)
        self.channel = parent
        self.binding.validate()
        self.deadline = time.monotonic() + min(self.seconds, self.binding.expires_unix_seconds - time.time())
        try:
            self.child = os.fork()
        except BaseException:
            child.close()
            raise
        if self.child == 0:
            parent.close()
            self.channel = child
            self._guardian()
            os._exit(97)
        child.close()
        result = self._receive(self.deadline)
        require(result.get('state') == 'PAUSED', 'Guardian declined pause')
        while time.monotonic() < self.deadline:
            if self.identity_checker(self.request) == 'T':
                self.assert_active()
                return
            time.sleep(min(0.005, max(0, self.deadline - time.monotonic())))
        raise Refused('Owner did not freeze within the original lease')

    def assert_active(self):
        self.binding.validate()
        require(self.started and not self.closed and not self.commit_sent
                and time.monotonic() < self.deadline, 'Frozen proof lease is not active')
        require(self.child is not None and os.waitpid(self.child, os.WNOHANG) == (0, 0),
                'Guardian exited before commit')
        require(not self._exit_ready() and self.identity_checker(self.request) == 'T',
                'Exact owner is not alive and frozen')
        require(time.monotonic() < self.deadline, 'Frozen lease expired during identity read')

    def commit_checkpointed_stop(self, *, proof_sha256, commit_record_sha256):
        """Irreversible command, valid only inside the caller's fresh proof flow.

        The adapter must fsync STOP_REQUESTED, revalidate ownership and the same
        frozen evidence, then call this before the original lease expires.
        Sending the authenticated frame is not cancelable by subsequent close().
        """
        self.assert_active()
        require(hex_digest(proof_sha256) and hex_digest(commit_record_sha256),
                'Missing frozen proof or durable commit-attempt digest')
        require(time.monotonic() + self.minimum_commit_remaining < self.deadline,
                'Too little original lease remains for a checkpointed commit')
        body = {'action': 'COMMIT_CHECKPOINTED_STOP', 'scope': self.scope,
                'proof_sha256': proof_sha256, 'commit_record_sha256': commit_record_sha256}
        # Mark before send: any interrupted/uncertain send is noncancelable/UNKNOWN.
        # Only the guardian can decide whether an authenticated command arrived.
        self.commit_sent = True
        self._send(body)
        result = self._receive(self.deadline + 0.5)
        if (result.get('state') != 'STOPPED_VERIFIED' or not self._exit_ready()
                or result.get('proof_sha256') != proof_sha256
                or result.get('commit_record_sha256') != commit_record_sha256
                or result.get('kill_accepted') is not True or result.get('pidfd_exit_ready') is not True):
            raise CommitUnknown('Checkpointed stop is unverified: ' + str(result.get('state')))
        return result

    def _guardian(self):
        did_stop = kill_accepted = False
        outcome = {'schema': 1, 'protocol': 'geo3k-checkpointed-stop-v1',
                   'guardian_pid': os.getpid(), 'scope': self.scope, 'state': 'RESUMED_NO_COMMIT',
                   'kill_accepted': False, 'pidfd_exit_ready': False,
                   'replacement_authorized': False}
        try:
            os.setsid()
            # Prevent inherited Python handlers interrupting the kill/accepted
            # bookkeeping boundary, and survive parent session termination.
            signal.pthread_sigmask(signal.SIG_BLOCK,
                set(signal.valid_signals()) - {signal.SIGKILL, signal.SIGSTOP})
            require(time.monotonic() < self.deadline, 'Guardian expired before stop')
            require(not select.select([self.channel], [], [], 0)[0], 'Canceled before pause')
            did_stop = True
            signal.pidfd_send_signal(self.pidfd, signal.SIGSTOP)
            self.channel.send(canonical({'state': 'PAUSED', 'nonce': self.nonce}))
            while time.monotonic() < self.deadline:
                ready = select.select([self.channel, self.pidfd], [], [],
                    max(0, self.deadline - time.monotonic()))[0]
                if self.pidfd in ready:
                    outcome['state'] = 'OWNER_EXITED_WITHOUT_COMMIT'
                    break
                if time.monotonic() >= self.deadline:
                    outcome['state'] = 'RESUMED_EXPIRED'
                    break
                if self.channel not in ready:
                    continue
                raw, _, flags, _ = self.channel.recvmsg(MAX_PACKET)
                if not raw:
                    outcome['state'] = 'RESUMED_PARENT_GONE'
                    break
                require(not flags & socket.MSG_TRUNC, 'Truncated command')
                frame = json.loads(raw)
                require(type(frame) is dict and set(frame) == {'body', 'mac'}, 'Malformed command')
                body = frame['body']
                expected = hmac.new(self.key, canonical(body), hashlib.sha256).hexdigest()
                require(isinstance(frame['mac'], str) and hmac.compare_digest(frame['mac'], expected),
                        'Unauthenticated command')
                require(body.get('scope') == self.scope, 'Commit intent/owner/nonce mismatch')
                if body.get('action') == 'RESUME':
                    outcome['state'] = 'RESUMED_CANCELED'
                    break
                require(set(body) == {'action', 'scope', 'proof_sha256', 'commit_record_sha256'}
                        and body['action'] == 'COMMIT_CHECKPOINTED_STOP'
                        and hex_digest(body['proof_sha256']) and hex_digest(body['commit_record_sha256']),
                        'Unsupported or incomplete commit command')
                require(time.monotonic() + self.minimum_commit_remaining < self.deadline,
                        'Commit arrived after the lease safety margin')
                self.binding.validate()
                require(self.identity_checker(self.request) == 'T' and self.frozen_checker(
                    self.request, deadline=self.deadline - self.minimum_commit_remaining),
                        'Exact owner is not entirely frozen')
                require(not self._exit_ready(), 'Owner exited before committed signal')
                require(time.monotonic() + self.minimum_commit_remaining < self.deadline,
                        'Frozen verification consumed the commit lease')
                self.binding.validate()
                outcome.update(proof_sha256=body['proof_sha256'],
                    commit_record_sha256=body['commit_record_sha256'],
                    signal_request_monotonic=time.monotonic(), signal='SIGKILL')
                # One deliberate exact-process fatal signal. No retry/escalation.
                signal.pidfd_send_signal(self.pidfd, signal.SIGKILL)
                kill_accepted = True
                outcome.update(kill_accepted=True, state='KILL_SENT_EXIT_UNCERTAIN')
                remaining = max(0, self.deadline - time.monotonic())
                if select.select([self.pidfd], [], [], remaining)[0]:
                    outcome.update(state='STOPPED_VERIFIED', pidfd_exit_ready=True)
                break
        except BaseException as error:
            outcome['error_type'] = type(error).__name__
            if not kill_accepted:
                outcome['state'] = 'RESUMED_REFUSED'
        finally:
            if self._exit_ready():
                outcome['pidfd_exit_ready'] = True
                if kill_accepted:
                    outcome['state'] = 'STOPPED_VERIFIED'
            if did_stop and not kill_accepted and not outcome['pidfd_exit_ready']:
                try:
                    signal.pidfd_send_signal(self.pidfd, signal.SIGCONT)
                except ProcessLookupError:
                    outcome['pidfd_exit_ready'] = self._exit_ready()
                except BaseException as error:
                    outcome.update(state='RESUME_UNCERTAIN', resume_error_type=type(error).__name__)
            # Outcome persistence is AFTER resume or accepted fatal kill, never
            # on the critical path while an uncommitted trainer remains frozen.
            outcome['completed_monotonic'] = time.monotonic()
            payload = canonical(outcome) + b'\n'
            try:
                with os.fdopen(os.dup(self.outcome_fd), 'wb') as stream:
                    stream.write(payload)
                    stream.flush()
                    os.fsync(stream.fileno())
                self.channel.send(payload)
            except BaseException:
                pass  # Missing/torn/unacknowledged record remains UNKNOWN.
            os._exit(0)

    def close(self):
        """Resume only through the guardian; never race it with parent SIGCONT."""
        if self.closed:
            return self.outcome
        if self.channel is not None:
            if not self.commit_sent and self.outcome is None:
                try:
                    self._send({'action': 'RESUME', 'scope': self.scope})
                    self._receive(max(self.deadline, time.monotonic()) + 0.5)
                except BaseException:
                    pass
            self.channel.close()
            self.channel = None
        if self.child:
            until = max(self.deadline, time.monotonic()) + 0.5
            while time.monotonic() < until:
                try:
                    if os.waitpid(self.child, os.WNOHANG)[0]:
                        break
                except ChildProcessError:
                    break
                time.sleep(0.005)
        for name in ('pidfd', 'outcome_fd'):
            descriptor = getattr(self, name)
            if descriptor is not None:
                os.close(descriptor)
                setattr(self, name, None)
        self.closed = True
        return self.outcome
