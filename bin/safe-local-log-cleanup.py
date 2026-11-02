#!/usr/bin/python3
"""Delete local gcloud logs older than RETENTION (by mtime), including inside today's directory."""
import datetime as dt
import errno
import fcntl
import json
import os
from pathlib import Path
import stat
import time

HOME = Path('/home/rebecca')
ROOT = HOME / '.config/gcloud/logs'
STATE = HOME / '.local/state/cloud-log-cleanup'
RETENTION = dt.timedelta(hours=6)

def open_log_paths(root):
    """Best-effort additional protection for open log files owned by this user."""
    held = set()
    for process in Path('/proc').iterdir():
        if not process.name.isdigit():
            continue
        try:
            if process.stat().st_uid != os.getuid():
                continue
            for fd in (process / 'fd').iterdir():
                try:
                    target = os.readlink(fd)
                    if target.startswith(str(root) + '/'):
                        held.add(target)
                except (FileNotFoundError, PermissionError, ProcessLookupError):
                    pass
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            pass
    return held

def clean(root, device, uid, cutoff, held):
    total = {'removed_files': 0, 'removed_bytes': 0, 'removed_directories': 0,
             'retained_recent_or_open': 0}
    for directory in sorted(root.iterdir()):
        try:
            day = dt.datetime.strptime(directory.name, '%Y.%m.%d').date()
        except ValueError:
            continue
        if day > cutoff.date():
            continue
        try:
            ds = directory.lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISDIR(ds.st_mode) or ds.st_dev != device or ds.st_uid != uid:
            continue
        count = size = 0
        with os.scandir(directory) as entries:
            for entry in entries:
                if not entry.name.endswith('.log'):
                    continue
                try:
                    info = entry.stat(follow_symlinks=False)
                    if not stat.S_ISREG(info.st_mode) or info.st_dev != device or info.st_uid != uid:
                        continue
                    if info.st_mtime >= cutoff.timestamp() or entry.path in held:
                        total['retained_recent_or_open'] += 1
                        continue
                    # Recheck identity and modification time immediately before unlink.
                    latest = os.stat(entry.path, follow_symlinks=False)
                    if (latest.st_ino, latest.st_mtime_ns, latest.st_size) != (info.st_ino, info.st_mtime_ns, info.st_size):
                        total['retained_recent_or_open'] += 1
                        continue
                    os.unlink(entry.path)
                    count += 1
                    size += info.st_size
                except FileNotFoundError:
                    continue
        total['removed_files'] += count
        total['removed_bytes'] += size
        if day >= dt.datetime.now(dt.timezone.utc).date():
            # gcloud may still be writing into today's directory; only prune its files.
            print(f'{directory.name}: removed {count} logs, {size / 1024**3:.3f} GiB', flush=True)
            continue
        try:
            directory.rmdir()
            total['removed_directories'] += 1
        except OSError as exc:
            if exc.errno not in (errno.ENOTEMPTY, errno.ENOENT):
                raise
        print(f'{directory.name}: removed {count} logs, {size / 1024**3:.3f} GiB', flush=True)
    return total

def main():
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / 'cleanup.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('Another cleanup is already running', flush=True)
            return
        if not ROOT.exists():
            return
        device = HOME.stat().st_dev
        if ROOT.resolve() != ROOT or ROOT.stat().st_dev != device:
            raise SystemExit('Refusing redirected or non-local log directory')
        now = dt.datetime.now(dt.timezone.utc)
        cutoff = now - RETENTION
        print(f'Keeping logs from {cutoff.isoformat()} onward', flush=True)
        started = time.time()
        result = clean(ROOT, device, os.getuid(), cutoff, open_log_paths(ROOT))
        result.update(started_at=now.isoformat(), finished_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                      cutoff_utc=cutoff.isoformat(), elapsed_seconds=round(time.time()-started, 2),
                      root=str(ROOT), retention=f'files modified within the last {RETENTION}')
        temporary = STATE / 'last-run.json.tmp'
        temporary.write_text(json.dumps(result, indent=2) + '\n')
        os.replace(temporary, STATE / 'last-run.json')
        print(json.dumps(result), flush=True)

if __name__ == '__main__':
    main()
