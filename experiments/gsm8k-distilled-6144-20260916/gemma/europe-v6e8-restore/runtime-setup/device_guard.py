"""Fail-closed worker-local device guard for the exact one-worker v6e-8 smoke."""
from pathlib import Path
import stat
import subprocess


def require_no_owners(result):
    # fuser uses 1 for no owners, but also for inaccessible descriptors/errors.
    # An error is not idleness; keep the full worker check in the launch adapter.
    if result.returncode != 1 or result.stdout.strip() or result.stderr.strip():
        raise RuntimeError('TPU devices occupied or ownership check inconclusive')


def check():
    paths = sorted(p for p in Path('/dev/vfio').iterdir() if p.name.isdecimal())
    devices = [p.stat() for p in paths]
    if (len(devices) != 8 or any(not stat.S_ISCHR(s.st_mode) for s in devices)
            or len({s.st_rdev for s in devices}) != 8):
        raise RuntimeError('Expected eight distinct v6e device nodes')
    require_no_owners(subprocess.run(['sudo', '-n', 'fuser', *map(str, paths)],
                                     capture_output=True, text=True, timeout=15))


if __name__ == '__main__':
    check()
