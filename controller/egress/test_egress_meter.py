import importlib.util, os, subprocess, sys, time
from pathlib import Path
import pytest

SRC = Path(__file__).with_name('egress_meter.py')
spec = importlib.util.spec_from_file_location('egress_meter', SRC); em = importlib.util.module_from_spec(spec); spec.loader.exec_module(em)


@pytest.fixture(autouse=True)
def no_real_gcloud_override(monkeypatch):
    # A metered shell exports EGRESS_REAL_GCLOUD; inherited, it sends the tests' fake TPU names to the real gcloud (vis-della 2026-11-02)
    monkeypatch.delenv('EGRESS_REAL_GCLOUD', raising=False)


@pytest.fixture
def box(tmp_path, monkeypatch):
    real = tmp_path / 'real'; real.mkdir()
    (real / 'gcloud').write_text('#!/bin/bash\necho "$*" >> "$CALLS"\necho -n 12345\necho -n ab >&2\ncat >> "$CALLS.stdin"\nexit ${FAKE_RC:-0}\n')
    (real / 'gcloud').chmod(0o755)
    shim = tmp_path / 'bin'; shim.mkdir(); (shim / 'gcloud').symlink_to(SRC)
    state = tmp_path / 'state'
    monkeypatch.setenv('EGRESS_STATE_DIR', str(state))
    env = dict(os.environ, PATH=f'{shim}:{real}:/usr/bin:/bin', CALLS=str(tmp_path / 'calls'), EGRESS_STATE_DIR=str(state))
    def run(*args, stdin=b'', **extra):
        return subprocess.run(['gcloud', *args], env={**env, **extra}, input=stdin, capture_output=True)
    return run, tmp_path


SSH = ['compute', 'tpus', 'tpu-vm', 'ssh', 'n', '--zone=z', '--command=true']
DESCRIBE = ['compute', 'tpus', 'tpu-vm', 'describe', 'n', '--zone=z']


def test_passes_output_rc_stdin_and_records(box):
    run, tmp = box
    p = run(*SSH, stdin=b'secret-on-stdin\n', FAKE_RC='3')
    assert (p.returncode, p.stdout, p.stderr) == (3, b'12345', b'ab')
    assert (tmp / 'calls.stdin').read_bytes() == b'secret-on-stdin\n'  # stdin reaches gcloud
    total = em.by_source()
    assert sum(total.values()) == 7 + em.SSH_OVERHEAD and next(iter(total)).endswith('/ssh')
    assert b'secret' not in em.day_file().read_bytes()


def test_over_cap_refuses_ssh_keeps_metadata(box):
    run, tmp = box
    em.record('x', em.CAP)
    p = run(*SSH)
    assert p.returncode == 255 and b'daily cap' in p.stderr and not (tmp / 'calls').exists()
    assert run(*DESCRIBE).returncode == 0 and 'describe' in (tmp / 'calls').read_text()
    assert em.summary()['over_cap'] is True


@pytest.mark.parametrize('args', [['storage', 'cat', 'gs://b/o'], ['alpha', 'storage', 'ls', 'gs://b'], ['compute', 'tpus', 'tpu-vm', 'scp', 'n:/x', '/tmp/x', '--zone=z']])
def test_always_refused(box, args):
    run, tmp = box
    assert run(*args).returncode == em.FORBIDDEN and not (tmp / 'calls').exists()


def test_scp_to_tpu_allowed(box):
    run, tmp = box
    assert run('compute', 'tpus', 'tpu-vm', 'scp', '/tmp/a', 'n:/x', '--zone=z').returncode == 0 and (tmp / 'calls').exists()


def test_large_output_counted(box, tmp_path):
    run, tmp = box
    (tmp / 'real' / 'gcloud').write_text('#!/bin/bash\nhead -c 3000000 /dev/zero\n')
    assert len(run(*DESCRIBE).stdout) == 3000000 and sum(em.by_source().values()) == 3000000 + em.API_OVERHEAD


def test_summary_two_days_and_top_source(box):
    assert em.summary() is None
    now = time.time()
    em.record('a', em.TARGET + 1, now - 86400); em.record('b', em.TARGET + 2, now); em.record('c', 5, now)
    s = em.summary(now)
    assert s['over_target_two_days'] and not s['over_cap'] and s['top_source'] == 'b' and s['today_bytes'] == em.TARGET + 7


def test_meter_requests_off_unless_enabled(monkeypatch, box):
    requests = pytest.importorskip('requests')
    orig = requests.Session.send
    monkeypatch.delenv('EGRESS_METER', raising=False)
    em.meter_requests('r'); assert requests.Session.send is orig
    monkeypatch.setenv('EGRESS_METER', '1')
    class R:
        content = b'x' * 10; headers = {'a': 'b'}
    monkeypatch.setattr(requests.Session, 'send', lambda self, request, **kw: R())
    em.meter_requests('r/tpu-api')
    requests.Session().send(None); em.flush()
    assert em.by_source()['r/tpu-api'] == 10 + 6


def test_old_rows_pruned(box):
    now = time.time()
    em.record('a', 1, now - 40 * 86400); old = em.day_file(now - 40 * 86400)
    os.utime(old, (now - 40 * 86400, now - 40 * 86400))
    em.record('b', 1, now)
    assert not old.exists()


def test_install_and_check_units(tmp_path, monkeypatch, capsys):
    fake = tmp_path / 'fake'; fake.mkdir()
    env_file = tmp_path / 'env'
    env_file.write_text('PATH=/snap/bin:/usr/bin OTHER=1')
    (fake / 'systemctl').write_text(f'#!/bin/bash\n[ "$2" = show-environment ] && echo PATH=/mgr/bin\n[ "$2" = show ] && cat {env_file}\nexit 0\n'); (fake / 'systemctl').chmod(0o755)
    (fake / 'gcloud').write_text('#!/bin/bash\n'); (fake / 'gcloud').chmod(0o755)
    monkeypatch.setenv('PATH', f'{fake}:/usr/bin:/bin'); monkeypatch.setenv('HOME', str(tmp_path)); monkeypatch.delenv('EGRESS_REAL_GCLOUD', raising=False)
    assert em.check_units(['u']) == 1
    em.install_units(['u', 'v.timer'])
    conf = (tmp_path / '.config/systemd/user/u.service.d/egress.conf').read_text()
    shim = em.HERE / 'bin'
    assert 'Environment=EGRESS_METER=1' in conf and f'Environment=PATH={shim}:/snap/bin:/usr/bin' in conf and f'EGRESS_REAL_GCLOUD={fake}/gcloud' in conf
    assert (tmp_path / '.config/systemd/user/v.service.d/egress.conf').exists()
    env_file.write_text(f'EGRESS_METER=1 PATH={shim}:/snap/bin:/usr/bin')
    assert em.check_units(['u.service']) == 0
    env_file.write_text('OTHER=1')  # no PATH of its own: inherits the manager's, not the installer's shell
    em.install_units(['w.service'])
    assert f'PATH={shim}:/mgr/bin' in (tmp_path / '.config/systemd/user/w.service.d/egress.conf').read_text()


# Exact argv shapes used by the controllers
JOBMAN_SCP = ['alpha', 'compute', 'tpus', 'tpu-vm', 'scp', '/tmp/f', 'rebecca@node:/home/rebecca/f', '--zone', 'us-east5-a', '--worker=0', '--quiet', '--project', 'vision-mix', '--scp-flag=-i', '--scp-flag=/k']
VERO_SCP = ['compute', 'tpus', 'tpu-vm', 'scp', '/tmp/b.tar', 'rebecca@node:/tmp/b.tar', '--project=vision-mix', '--zone=z', '--worker=0', '--quiet']
JOBMAN_SSH = ['alpha', 'compute', 'tpus', 'tpu-vm', 'ssh', 'rebecca@node', '--zone', 'us-east5-a', '--worker=0', '--quiet', '--command', 'bash -lc true', '--project', 'vision-mix']
BOARD_SSH = ['compute', 'tpus', 'tpu-vm', 'ssh', 'rebecca@node', '--project=p', '--zone=z', '--worker=0', '--plain', '--quiet', '--command=true', '--', '-i', '/k', '-o', 'HostKeyAlias=a:b']


@pytest.mark.parametrize('args,kind', [(JOBMAN_SCP, 'other'), (VERO_SCP, 'other'), (JOBMAN_SSH, 'ssh'), (BOARD_SSH, 'ssh'),
                                       (['compute', 'tpus', 'tpu-vm', 'scp', 'rebecca@node:/x', '/tmp/x', '--zone', 'z', '--project', 'p'], 'forbidden'),
                                       (['compute', 'tpus', 'tpu-vm', 'describe', 'n', '--zone', 'z'], 'other')])
def test_classify_real_argv(args, kind):
    assert em.classify(args)[0] == kind


def test_jobman_ssh_runs_over_the_cap(box):
    run, tmp = box
    em.record('x', em.CAP)
    assert run(*JOBMAN_SSH).returncode == 0 and (tmp / 'calls').exists()
    assert run(*JOBMAN_SCP).returncode == 0


def test_tpu_api_bytes_do_not_trigger_the_cap(box):
    run, tmp = box
    em.record('recovery/tpu-api', em.CAP * 2)
    assert run(*SSH).returncode == 0 and not em.summary()['over_cap']
    assert em.summary()['today_bytes'] > em.CAP
