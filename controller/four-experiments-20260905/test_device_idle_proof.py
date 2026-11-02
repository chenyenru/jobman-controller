"""Do not mistake unreadable bucket descriptors for idle TPU evidence."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import inference_worker as worker


WARNING = 'Cannot stat file /proc/490158/fd/5: Permission denied\n'


def command_result(code=1, out='', err=WARNING):
    return SimpleNamespace(returncode=code, stdout=out, stderr=err)


def context(tmp_path, monkeypatch):
    for number in range(8):
        (tmp_path / str(number)).touch()
    monkeypatch.setattr(worker, 'Path', lambda path: tmp_path)
    paths = sorted(str(path) for path in tmp_path.iterdir())
    proof = dict(targets=[dict(path=path, dev='0:5', ino=i + 200, rdev=i + 61000) for i, path in enumerate(paths)],
        fds=[dict(pid=490158, fd=5, start_ticks='50000', namespace='mnt:[100]', mount_id=418,
                  ino=107035, dev='0:45', mount_options=['nodev', 'nosuid', 'rw'], filesystem='fuse.gcsfuse')])
    return proof


def kernel(proof):
    return command_result(0, json.dumps(proof), '')


def run_sequence(monkeypatch, sequence):
    calls = []
    def run(args, **kwargs):
        calls.append(args)
        return sequence.pop(0)
    monkeypatch.setattr(worker.subprocess, 'run', run)
    return calls


def test_false_positive_gemma_log_requires_stable_proof_around_repeat(tmp_path, monkeypatch):
    proof = context(tmp_path, monkeypatch)
    calls = run_sequence(monkeypatch, [command_result(), kernel(proof), command_result(), kernel(proof)])
    assert worker.device_pids('vfio', 8) == []
    assert [command[2] for command in calls] == ['fuser', 'python3', 'fuser', 'python3']
    payload = json.loads(calls[1][-1])
    assert payload['warnings'] == [[490158, 5]]
    assert '/home/rebecca/bucket' not in calls[1][4]
    compile(calls[1][4], 'kernel-proof', 'exec')


@pytest.mark.parametrize('change', ['pid_reuse', 'fd_reuse', 'namespace', 'target_replaced'])
def test_process_fd_or_device_race_refuses_idle(tmp_path, monkeypatch, change):
    before = context(tmp_path, monkeypatch)
    after = copy.deepcopy(before)
    if change == 'pid_reuse':
        after['fds'][0]['start_ticks'] = '50001'
    elif change == 'fd_reuse':
        after['fds'][0]['ino'] += 1
    elif change == 'namespace':
        after['fds'][0]['namespace'] = 'mnt:[101]'
    else:
        after['targets'][0]['ino'] += 1000
    run_sequence(monkeypatch, [command_result(), kernel(before), command_result(), kernel(after)])
    assert worker.device_pids('vfio', 8) is None


@pytest.mark.parametrize('change', ['target_device', 'target_object', 'not_nodev', 'unknown_filesystem'])
def test_unproved_warning_descriptor_is_never_excluded(tmp_path, monkeypatch, change):
    proof = context(tmp_path, monkeypatch)
    if change == 'target_device':
        proof['fds'][0]['dev'] = '0:5'
    elif change == 'target_object':
        proof['fds'][0].update(dev='0:5', ino=200)
    elif change == 'not_nodev':
        proof['fds'][0]['mount_options'].remove('nodev')
    else:
        proof['fds'][0]['filesystem'] = 'ext4'
    run_sequence(monkeypatch, [command_result(), kernel(proof)])
    assert worker.device_pids('vfio', 8) is None


def test_device_acquired_during_recheck_returns_owner_not_idle(tmp_path, monkeypatch):
    proof = context(tmp_path, monkeypatch)
    run_sequence(monkeypatch, [command_result(), kernel(proof), command_result(0, ' 2461512 ', '/dev/vfio/0:\n')])
    assert worker.device_pids('vfio', 8) == [2461512]


def test_unreadable_kernel_metadata_stays_unknown(tmp_path, monkeypatch):
    context(tmp_path, monkeypatch)
    run_sequence(monkeypatch, [command_result(), command_result(1, '', 'permission denied')])
    assert worker.device_pids('vfio', 8) is None


def test_new_warning_on_repeat_stays_unknown(tmp_path, monkeypatch):
    proof = context(tmp_path, monkeypatch)
    run_sequence(monkeypatch, [command_result(), kernel(proof), command_result(err=WARNING + 'Cannot stat file /proc/814121/fd/5: Permission denied\n')])
    assert worker.device_pids('vfio', 8) is None


def test_unexpected_warning_format_never_invokes_exception_path(tmp_path, monkeypatch):
    context(tmp_path, monkeypatch)
    calls = run_sequence(monkeypatch, [command_result(err='Cannot stat file /dev/vfio/0: Permission denied\n')])
    assert worker.device_pids('vfio', 8) is None
    assert len(calls) == 1
