"""Kernel-observation edge cases; no cloud, SSH, or real device access."""
import ast
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from types import SimpleNamespace

import pytest


def probe(*, run_id=None, fuser_code=0, stdout='123', reused=False, expected=None, stat_error=None):
    source = Path(__file__).with_name('shared_inference_controller.py').read_text()
    module = ast.parse(source)
    encoded = next(ast.literal_eval(node.value) for node in module.body
                   if isinstance(node, ast.Assign) and any(
                       isinstance(name, ast.Name) and name.id == 'PROBE' for name in node.targets))
    tree = ast.parse(encoded)
    tree.body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    stat_reads = []

    class KernelPath:
        def __init__(self, path):
            self.path = PurePosixPath(path)

        @property
        def name(self):
            return self.path.name

        def __truediv__(self, name):
            return KernelPath(self.path / name)

        def __str__(self):
            return str(self.path)

        def iterdir(self):
            names = ['0', '1', '2', '3'] if str(self.path) == '/dev/vfio' else ['123']
            return [self / name for name in names]

        def read_bytes(self):
            return b'JOBMAN_SHARED_RUN_ID=' + b'a' * 32 + b'\0'

        def read_text(self):
            if str(self.path) == '/proc/sys/kernel/random/boot_id':
                return 'boot-id'
            if stat_error:
                raise stat_error
            stat_reads.append(1)
            ticks = '20' if reused and len(stat_reads) > 1 else '10'
            return '123 (evaluator) ' + ' '.join(['S'] + ['0'] * 18 + [ticks])

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def read(self):
            return b'projects/p/zones/us-east5-b'

    output = []
    namespace = dict(REQUEST={'zone': 'us-east5-b', 'family': 'vfio', 'chips': 4, 'run_id': run_id,
                             'expected_identities': expected or []},
        Path=KernelPath, hashlib=hashlib, json=json, re=re, time=SimpleNamespace(time=lambda: 100),
        urllib=SimpleNamespace(request=SimpleNamespace(Request=lambda *a, **k: None,
                                                       urlopen=lambda *a, **k: Response())),
        subprocess=SimpleNamespace(check_output=lambda *a, **k: 'ext4',
            run=lambda *a, **k: SimpleNamespace(returncode=fuser_code, stdout=stdout, stderr='')),
        device_pids=lambda *a: list(map(int,stdout.split())) if fuser_code==0 and stdout.strip() else [] if fuser_code==1 and not stdout else None,
        print=output.append)
    exec(compile(tree, '<shared-probe>', 'exec'), namespace)
    return json.loads(output[-1].split('=', 1)[1])


def test_bootstrapping_shared_process_prevents_idle_without_run_filter():
    result = probe(fuser_code=1, stdout='')
    assert result['processes'][0]['pid'] == 123
    assert result['idle'] is False


def test_empty_successful_fuser_is_unknown_not_idle():
    result = probe(run_id='b' * 32, stdout='')
    assert result['device_pids'] is None
    assert result['idle'] is False


def test_pid_reused_across_device_probe_loses_workload_attribution():
    result = probe(run_id='a' * 32, reused=True)
    assert result['device_pids'] == [123]
    assert result['processes'] == []
    assert result['idle'] is False


@pytest.mark.parametrize('error,state', [(PermissionError(), 'UNKNOWN'), (FileNotFoundError(), 'ABSENT')])
def test_registered_process_read_errors_do_not_conflate_unknown_with_absent(error, state):
    identity = {'pid': 123, 'pid_start_ticks': '10', 'boot_id': 'boot-id'}
    result = probe(expected=[identity], stat_error=error, fuser_code=1, stdout='')
    assert result['expected_processes'] == [{'identity': identity, 'state': state}]
    assert result['idle'] is (state == 'ABSENT')
