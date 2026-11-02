#!/usr/bin/env python3
"""GCP -> controller egress meter for vis-della (jobman-agents/MIGRATION-VIS-DELLA.md section 5).

Every read goes through this file: units find it as `gcloud` first on PATH (bin/gcloud is a symlink to it), and recovery's direct TPU API
calls are counted by meter_requests(). Each read appends `timestamp, source, bytes` to <state>/egress-YYYYMMDD.tsv (UTC day).
- Over CAP in a UTC day, counting everything except recovery's TPU API responses (not known to be billed): supervisors' SSH is refused with
  exit 255, what a lost connection returns. Jobman's own SSH (`gcloud alpha`) still runs: during prepare it turns a 255 into deleting the TPU
  and any other failure into a fatal queue error, and capacity holds must survive. TPU list/describe and API calls keep working, so recovery
  continues on metadata. exp-status warns and the digest notifies the user.
- Over TARGET two days running: exp-status warns with the top source and the digest notifies the user.
- Always refused (exit 77): `gcloud storage` (vis-della makes no Cloud Storage calls) and `tpu-vm scp` from a TPU.
Plain `ssh` does not pass through here: gemma-grpo-fp32-budget-rerun's controller uses it and is not counted.
Counted bytes are stdout + stderr + a fixed overhead per call, an estimate: check it against GCP billing (plan Phase 4).

usage: egress_meter.py report | install-units UNIT... | check-units UNIT...
Nothing is active on a controller until install-units; the old controller (free in-region reads) stays unmetered.
"""
import atexit
import collections
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGET, CAP = 300 * 10**6, 10**9  # bytes per UTC day
# One `gcloud tpu-vm ssh` measured 2026-11-02: 3,188 bytes received by ssh with empty output, plus a ~1.5 KB node describe before connecting.
SSH_OVERHEAD = 6000
API_OVERHEAD = 2000  # other gcloud calls: --format can print far less than the API response
KEEP_DAYS = 30
FLUSH_EVERY = 60
REFUSED_SSH, FORBIDDEN = 255, 77
API_SOURCE_SUFFIX = '/tpu-api'
# gcloud flags callers pass with a separate value; without this the value reads as a positional (Jobman: `--zone us-east5-a`)
VALUE_FLAGS = {'--zone', '--project', '--worker', '--command', '--ssh-flag', '--scp-flag', '--format', '--ssh-key-file', '--account', '--region',
               '--node-id', '--configuration', '--verbosity', '--filter'}


def state_dir():
    return Path(os.environ.get('EGRESS_STATE_DIR') or Path.home() / 'controller' / 'state')


def day_file(when=None):
    return state_dir() / f'egress-{time.strftime("%Y%m%d", time.gmtime(when if when is not None else time.time()))}.tsv'


def record(source, n, when=None):
    """Append one row; a single O_APPEND write, so concurrent units do not interleave."""
    now = when if when is not None else time.time()
    path = day_file(now)
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    line = f'{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))}\t{source}\t{int(n)}\n'.encode()
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, line)
    finally:
        os.close(fd)
    if new:
        for old in state_dir().glob('egress-*.tsv'):
            if now - old.stat().st_mtime > KEEP_DAYS * 86400:
                old.unlink(missing_ok=True)


def by_source(when=None):
    totals = collections.Counter()
    try:
        with open(day_file(when)) as f:
            for line in f:
                parts = line.rstrip('\n').split('\t')
                if len(parts) == 3 and parts[2].isdigit():
                    totals[parts[1]] += int(parts[2])
    except FileNotFoundError:
        pass
    return totals


def capped(totals):
    return sum(n for source, n in totals.items() if not source.endswith(API_SOURCE_SUFFIX))


def summary(now=None):
    """For exp-status and the digest; None when this controller has never metered anything."""
    now = time.time() if now is None else now
    if not day_file(now).exists() and not day_file(now - 86400).exists():
        return None
    today, yesterday = by_source(now), by_source(now - 86400)
    t, y = sum(today.values()), sum(yesterday.values())
    top = (today or yesterday).most_common(1)
    return dict(today_bytes=t, yesterday_bytes=y, target=TARGET, cap=CAP, over_cap=capped(today) >= CAP, over_target_two_days=t > TARGET and y > TARGET,
                top_source=top[0][0] if top else None, top_bytes=top[0][1] if top else 0)


# ---------- recovery's direct TPU API calls ----------

_pending, _flushed_at, _lock = collections.Counter(), time.time(), threading.Lock()


def flush():
    global _flushed_at
    with _lock:
        rows, _flushed_at = dict(_pending), time.time()
        _pending.clear()
    for source, n in rows.items():
        record(source, n)


def add(source, n):
    """Buffered record for frequent small reads: one row per source per minute."""
    with _lock:
        _pending[source] += n
        due = time.time() - _flushed_at >= FLUSH_EVERY
    if due:
        flush()


def meter_requests(source):
    """Count every requests.Session response in this process. No-op unless the unit has EGRESS_METER=1 (set by install-units)."""
    if os.environ.get('EGRESS_METER') != '1':
        return
    import requests  # pylint: disable=import-outside-toplevel
    send = requests.Session.send

    def metered(self, request, **kw):
        r = send(self, request, **kw)
        try:
            body = 0 if kw.get('stream') else len(r.content)
            add(source, body + sum(len(k) + len(v) + 4 for k, v in r.headers.items()))
        except Exception:  # pylint: disable=broad-except
            pass  # the meter never breaks recovery
        return r
    requests.Session.send = metered
    atexit.register(flush)


# ---------- the gcloud shim ----------

def positionals(args):
    pos, skip = [], False
    for a in args:
        if a == '--':  # the rest goes to ssh
            break
        if skip:
            skip = False
        elif a.startswith('-'):
            skip = a in VALUE_FLAGS
        else:
            pos.append(a)
    return pos


def classify(args):
    """(kind, reason): kind is 'ssh' (refused over the cap), 'forbidden' (always refused) or 'other'."""
    pos = positionals(args)
    if pos[:1] in (['alpha'], ['beta']):
        pos = pos[1:]
    if pos[:1] == ['storage']:
        return 'forbidden', 'vis-della makes no Cloud Storage calls: run this on a TPU in the bucket\'s region'
    if 'scp' in pos and pos[:1] == ['compute']:
        paths = pos[pos.index('scp') + 1:]
        if any(':' in a for a in paths[:-1]):
            return 'forbidden', 'no scp from a TPU to the controller'
        return 'other', None
    if 'ssh' in pos and pos[:1] == ['compute']:
        return 'ssh', None
    return 'other', None


def unit_source():
    """The systemd unit running this process, else 'shell'."""
    try:
        m = re.findall(r'([\w@.\-]+)\.service', Path('/proc/self/cgroup').read_text())
        names = [x for x in m if not x.startswith('user@')]
        return names[-1] if names else 'shell'
    except OSError:
        return 'shell'


def verb(args):
    pos = positionals(args)
    if pos[:1] in (['alpha'], ['beta']):
        pos = pos[1:]
    for v in ('ssh', 'scp', 'describe', 'list'):
        if v in pos:
            return v
    return pos[0] if pos else 'gcloud'


def real_gcloud():
    if os.environ.get('EGRESS_REAL_GCLOUD'):
        return os.environ['EGRESS_REAL_GCLOUD']
    me = Path(__file__).resolve()
    for d in os.environ.get('PATH', '').split(os.pathsep):
        c = Path(d or '.') / 'gcloud'
        if c.is_file() and os.access(c, os.X_OK) and c.resolve() != me:
            return str(c)
    sys.exit('egress meter: no real gcloud on PATH')


def safe_record(source, n):
    try:
        record(source, n)
    except OSError as e:  # e.g. a full disk: the meter never breaks recovery
        print(f'egress meter: not recorded: {e}', file=sys.stderr)


def shim(args):
    kind, reason = classify(args)
    source = f'{unit_source()}/{verb(args)}'
    if kind == 'forbidden':
        safe_record(f'{source}/refused', 0)
        print(f'egress meter: refused: {reason}', file=sys.stderr)
        return FORBIDDEN
    if kind == 'ssh' and positionals(args)[0] != 'alpha' and capped(by_source()) >= CAP:
        safe_record(f'{source}/refused', 0)
        print(f'egress meter: refused: over the {CAP // 10**6} MB daily cap; SSH resumes at 00:00 UTC', file=sys.stderr)
        return REFUSED_SSH

    def die_with_parent():  # a caller's timeout SIGKILLs this shim: do not leave the real gcloud behind
        import ctypes  # pylint: disable=import-outside-toplevel
        ctypes.CDLL('libc.so.6').prctl(1, signal.SIGTERM)

    # stdin is inherited: scp and stdin-fed commands behave as without the shim
    p = subprocess.Popen([real_gcloud(), *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, preexec_fn=die_with_parent)  # pylint: disable=subprocess-popen-preexec-fn
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda n, _f: p.send_signal(n))
    counts, lock = dict(unrecorded=SSH_OVERHEAD if kind == 'ssh' else API_OVERHEAD), threading.Lock()

    def copy(src, dst):
        alive = True
        while True:
            chunk = os.read(src.fileno(), 65536)
            if not chunk:
                return
            with lock:
                counts['unrecorded'] += len(chunk)
                big = counts['unrecorded'] >= 2**20
                n, counts['unrecorded'] = (counts['unrecorded'], 0) if big else (0, counts['unrecorded'])
            if big:  # a large read that then hits a caller's timeout is still counted
                safe_record(source, n)
            if alive:
                try:
                    dst.write(chunk)
                    dst.flush()
                except OSError:
                    alive = False  # keep draining so gcloud finishes and the bytes are counted

    threads = [threading.Thread(target=copy, args=a) for a in ((p.stdout, sys.stdout.buffer), (p.stderr, sys.stderr.buffer))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    rc = p.wait()
    safe_record(source, counts['unrecorded'])
    return rc if rc >= 0 else 128 - rc


# ---------- installing on the controller ----------

def service_name(unit):
    """Drop-ins and environment belong on the service: a timer's work runs in its .service, and a bare name would make an ignored `name.d`."""
    return unit[:-len('.timer')] + '.service' if unit.endswith('.timer') else unit if unit.endswith('.service') else unit + '.service'


def unit_env(unit):
    out = subprocess.run(['systemctl', '--user', 'show', unit, '-p', 'Environment', '--value'], capture_output=True, text=True, check=True).stdout
    return dict(x.split('=', 1) for x in shlex.split(out) if '=' in x)


def manager_path():
    out = subprocess.run(['systemctl', '--user', 'show-environment'], capture_output=True, text=True, check=True).stdout
    return next((x[len('PATH='):] for x in out.splitlines() if x.startswith('PATH=')), '/usr/local/bin:/usr/bin:/bin')


def install_units(units):
    """Link bin/gcloud and give each service a drop-in: shim first on the PATH it already has, the real gcloud named (it may be on this shell's
    PATH only, e.g. ~/google-cloud-sdk/bin), EGRESS_METER=1."""
    real = real_gcloud()
    link = HERE / 'bin' / 'gcloud'
    link.parent.mkdir(exist_ok=True)
    if not link.is_symlink():
        link.symlink_to('../egress_meter.py')
    (HERE / 'egress_meter.py').chmod(0o755)
    for unit in map(service_name, units):
        base = unit_env(unit).get('PATH') or manager_path()
        base = ':'.join(d for d in base.split(':') if d != str(link.parent))
        d = Path.home() / '.config' / 'systemd' / 'user' / f'{unit}.d'
        d.mkdir(parents=True, exist_ok=True)
        (d / 'egress.conf').write_text(f'[Service]\nEnvironment=EGRESS_METER=1\nEnvironment=EGRESS_REAL_GCLOUD={real}\nEnvironment=PATH={link.parent}:{base}\n')
    subprocess.run(['systemctl', '--user', 'daemon-reload'], check=True)


def check_units(units):
    bad = []
    for unit in map(service_name, units):
        env = unit_env(unit)
        if env.get('EGRESS_METER') != '1' or not env.get('PATH', '').startswith(str(HERE / 'bin') + ':'):
            bad.append(unit)
    print('all metered' if not bad else f'not metered: {" ".join(bad)}')
    return 1 if bad else 0


def main(argv):
    if Path(argv[0]).name == 'gcloud':
        return shim(argv[1:])
    cmd = argv[1] if len(argv) > 1 else 'report'
    if cmd == 'report':
        print(json.dumps(summary(), indent=1))
        for source, n in by_source().most_common(15):
            print(f'{n / 10**6:10.1f} MB  {source}')
        return 0
    if cmd == 'install-units':
        return install_units(argv[2:]) or 0
    if cmd == 'check-units':
        return check_units(argv[2:])
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv))
