"""STAGED ONLY: Linux exact-process pause, independently resumed within <=5s.

No CLI. Never called by the local fixture tests. The child watchdog owns both
SIGSTOP and unconditional SIGCONT on one inherited pidfd. Controller disconnect,
parent exceptions/exit, and a hung parent cannot cancel that resume. No kill,
restart, cloud operations, device API, or queued SIGTERM exists here.
"""
from __future__ import annotations

import itertools
import os
from pathlib import Path
import select
import signal
import threading
import time

from safe_boundary import Refused, ROOT, require


def process_identity(pid):
    raw = Path(f'/proc/{pid}/stat').read_text()
    fields = raw[raw.rfind(')') + 2:].split()
    return fields[0], int(fields[19])


def checked_identity(request):
    require(Path('/proc/sys/kernel/random/boot_id').read_text().strip() == request.boot_id, 'Boot changed')
    state, ticks = process_identity(request.pid)
    require(ticks == request.start_ticks and state not in ('Z', 'X'), 'PID identity changed or exited')
    cmdline = Path(f'/proc/{request.pid}/cmdline').read_bytes().split(b'\0')
    expected = f'{ROOT}/fleet-{request.token}/multihost_entry.py'.encode()
    require(expected in cmdline, 'Trainer entrypoint identity changed')
    # Exact environment match; values never returned, persisted, or printed.
    environment = Path(f'/proc/{request.pid}/environ').read_bytes().split(b'\0')
    require(f'GEO3K_DEPLOYMENT_TOKEN={request.token}'.encode() in environment, 'Trainer token changed')
    return state


def require_single_os_thread():
    """Reject native library threads that threading.active_count cannot see.

    This guard is intended for a dedicated adapter helper without a numerical
    runtime. Inspect at most two local proc entries; more than one is enough to
    refuse the fork. The only accepted task is this process's main thread.
    """
    require(threading.active_count() == 1, 'Watchdog fork requires one Python thread')
    try:
        with os.scandir('/proc/self/task') as tasks:
            names = [entry.name for entry in itertools.islice(tasks, 2)]
    except OSError as exc:
        raise Refused('Cannot prove the adapter helper has one OS thread') from exc
    require(names == [str(os.getpid())],
            'Watchdog fork requires a dedicated single-OS-thread adapter helper')


class PidfdPause:
    """Instantiate only inside the adapter's validated ownership fence.

    Process operations are real if start() is called. This prototype is not
    installed or wired into production. A separate all-thread-stopped snapshot
    check is mandatory before interpreting the log as a boundary proof.
    """
    def __init__(self, request, seconds=3.0):
        require(0 < seconds <= 5, 'Invalid pause budget')
        self.request, self.seconds, self.clock = request, seconds, time.monotonic
        self.deadline = 0.0
        self.pidfd = self.control = self.child = self.ack = None
        self.started = False
        self.resumed = False

    def start(self):
        require(not self.started, 'Pause guard is single-use')
        require_single_os_thread()
        require(checked_identity(self.request) not in ('T', 't'), 'Trainer was already stopped')
        self.started = True
        self.pidfd = os.pidfd_open(self.request.pid)
        # Re-read identity after opening pidfd to reject exit/PID-reuse races.
        require(checked_identity(self.request) not in ('T', 't'), 'Trainer stopped before guard armed')
        control_read, self.control = os.pipe()
        self.ack, ack_write = os.pipe()
        self.deadline = self.clock() + self.seconds
        try:
            self.child = os.fork()
        except BaseException:
            os.close(control_read)
            os.close(ack_write)
            raise
        if self.child == 0:
            os.close(self.control)
            os.close(self.ack)
            did_stop = False
            try:
                # Detach and ignore disconnect/group termination BEFORE any
                # stop. A controller SSH loss must not kill the watchdog.
                os.setsid()
                for signum in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
                    signal.signal(signum, signal.SIG_IGN)
                # Ensure no cancellation/expiry before issuing the stop.
                if time.monotonic() < self.deadline and not select.select([control_read], [], [], 0)[0]:
                    did_stop = True
                    signal.pidfd_send_signal(self.pidfd, signal.SIGSTOP)
                    os.write(ack_write, b'S')
                    remaining = max(0.0, self.deadline - time.monotonic())
                    if remaining:
                        select.select([control_read], [], [], remaining)
            except BaseException:
                pass
            finally:
                try:
                    if did_stop:
                        signal.pidfd_send_signal(self.pidfd, signal.SIGCONT)
                except ProcessLookupError:
                    pass
                except BaseException:
                    # Retry one time on interrupted syscall; the adapter also
                    # sends SIGCONT in cleanup. Never silently report success.
                    try:
                        signal.pidfd_send_signal(self.pidfd, signal.SIGCONT)
                    except BaseException:
                        pass
                try:
                    os.write(ack_write, b'C')
                except BaseException:
                    pass
                os._exit(0)
        os.close(control_read)
        os.close(ack_write)
        wait = max(0.0, self.deadline - self.clock())
        require(wait and select.select([self.ack], [], [], wait)[0], 'Watchdog did not acknowledge stop')
        require(os.read(self.ack, 1) == b'S', 'Watchdog declined pause')
        while self.clock() < self.deadline:
            if checked_identity(self.request) in ('T', 't'):
                self.assert_active()
                return
            time.sleep(min(0.01, max(0, self.deadline - self.clock())))
        raise Refused('Trainer did not stop within bounded pause budget')

    def assert_active(self):
        require(self.started and not self.resumed and self.clock() < self.deadline,
                'Frozen proof lease expired or already resumed')
        require(self.child is not None and os.waitpid(self.child, os.WNOHANG) == (0, 0),
                'Watchdog already exited')
        require(checked_identity(self.request) in ('T', 't'), 'Trainer is no longer stopped')

    def resume(self):
        if self.resumed:
            return
        # EOF requests immediate guardian resume; there is no disarm command.
        if self.control is not None:
            os.close(self.control)
            self.control = None
        error = None
        if self.pidfd is not None and self.child is not None:
            try:
                signal.pidfd_send_signal(self.pidfd, signal.SIGCONT)
            except ProcessLookupError:
                pass
            except BaseException as exc:
                error = exc
        # Bounded wait, including start() failure before stop acknowledgement.
        # The guardian remains alive if this wait expires; never cancel it.
        if self.child:
            finish_by = max(self.deadline, self.clock()) + 0.5
            reaped = False
            while self.clock() < finish_by:
                try:
                    child, _ = os.waitpid(self.child, os.WNOHANG)
                except ChildProcessError:
                    reaped = True
                    break
                if child:
                    reaped = True
                    break
                time.sleep(0.01)
            if not reaped:
                raise Refused('Resume confirmation timed out; watchdog remains armed')
        if error:
            raise Refused('Direct resume failed; watchdog was left armed') from error
        try:
            state, ticks = process_identity(self.request.pid)
            require(ticks == self.request.start_ticks and state not in ('T', 't', 'Z', 'X'),
                    'Exact trainer is not alive and resumed; no successful proof')
        except FileNotFoundError as exc:
            raise Refused('Exact trainer exited; no successful proof') from exc
        finally:
            for name in ('pidfd', 'ack'):
                descriptor = getattr(self, name)
                if descriptor is not None:
                    os.close(descriptor)
                    setattr(self, name, None)
        self.resumed = True
