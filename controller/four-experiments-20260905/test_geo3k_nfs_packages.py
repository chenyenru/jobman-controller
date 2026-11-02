"""Package-lock contention must not stall fleet scheduling or touch upgrades."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest


def package_helper(*, installed=False, lock_rc=1, lock_stdout='', lock_stderr='', installer_rc=0):
    path = Path(__file__).parent / 'geo3k-east5-v6e32/setup_shared.py'
    tree = ast.parse(path.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'ensure_package')
    calls = []
    state = {'installed': installed}

    def run(command, **kwargs):
        calls.append(command)
        if command[0] == 'dpkg-query':
            return SimpleNamespace(returncode=0 if state['installed'] else 1,
                stdout='install ok installed' if state['installed'] else '', stderr='')
        if 'fuser' in command:
            return SimpleNamespace(returncode=lock_rc, stdout=lock_stdout, stderr=lock_stderr)
        assert 'apt-get' in command
        state['installed'] = installer_rc == 0
        return SimpleNamespace(returncode=installer_rc)

    namespace = {'subprocess': SimpleNamespace(run=run),
                 'Path': lambda *_: SimpleNamespace(stat=lambda: object())}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['ensure_package'], calls


@pytest.mark.parametrize('lock_rc,stdout,stderr', [
    (0, '19503', ''), (0, '', ''), (1, '', 'permission denied'), (127, '', 'fuser unavailable'),
])
def test_busy_or_unknown_package_lock_never_starts_installer(lock_rc, stdout, stderr):
    ensure, calls = package_helper(lock_rc=lock_rc, lock_stdout=stdout, lock_stderr=stderr)
    result = ensure('nfs-common')
    assert result['state'] == 'BLOCKED_DEPENDENCY'
    assert not any('apt-get' in command for command in calls)
    assert not any(command[0] in {'kill', 'rm', 'systemctl'} for command in calls)


def test_installed_dependency_bypasses_even_busy_package_manager():
    ensure, calls = package_helper(installed=True, lock_rc=0, lock_stdout='19503')
    assert ensure('nfs-common') == {'package': 'nfs-common', 'state': 'READY', 'already_installed': True}
    assert len(calls) == 1 and calls[0][0] == 'dpkg-query'


def test_unlocked_dependency_installs_with_short_race_timeout_then_verifies():
    ensure, calls = package_helper()
    assert ensure('nfs-kernel-server')['state'] == 'READY'
    installers = [command for command in calls if 'apt-get' in command]
    assert len(installers) == 1
    assert 'DPkg::Lock::Timeout=5' in installers[0]
    assert calls[-1][0] == 'dpkg-query'


def test_apt_race_failure_reports_retryable_dependency_without_retry_loop():
    ensure, calls = package_helper(installer_rc=100)
    result = ensure('nfs-common')
    assert result['state'] == 'BLOCKED_DEPENDENCY'
    assert result['installer_returncode'] == 100
    assert len([command for command in calls if 'apt-get' in command]) == 1
