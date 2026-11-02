"""Staged snapshot of reviewed exact-process and OS-thread preflights."""
import itertools
import os
from pathlib import Path
import threading
from boundary_proof import Refused, ROOT, require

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
