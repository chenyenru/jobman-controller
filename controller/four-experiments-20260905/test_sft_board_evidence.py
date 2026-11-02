from pathlib import Path
import os
import re
import stat
import subprocess
from types import SimpleNamespace

import pytest

from launch_posttraining98k_sft import REMOTE_PROBE


def evidence(result, *, present=False):
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        assert command == ["sudo", "-n", "fuser", "/dev/null"]
        assert kwargs["timeout"] == 5
        if isinstance(result, Exception):
            raise result
        return result
    namespace = dict(devices=["/dev/null"], expected_local_devices=1, stat=stat, os=os,
        re=re, Path=Path, subprocess=SimpleNamespace(run=run, TimeoutExpired=subprocess.TimeoutExpired),
        trainer_active=present, unit_active=False, claimed_active=False)
    source = REMOTE_PROBE.split("# Dashboard evidence is separate", 1)[1].split("value={'index'", 1)[0]
    exec("# Dashboard evidence is separate" + source, namespace)
    assert len(calls) == 1
    return namespace


@pytest.mark.parametrize("code,out,err,expected", [
    (1, "", "", []),
    (1, "", "Cannot stat /proc/fd: Permission denied", None),
    (2, "", "permission denied", None),
    (0, " 123 456 ", "/dev/null:", [123, 456]),
    (0, "unrecognized", "", None),
])
def test_dashboard_ownership_does_not_treat_unknown_fuser_result_as_idle(code,out,err,expected):
    result = evidence(SimpleNamespace(returncode=code, stdout=out, stderr=err))
    assert result["board_device_pids"] == expected
    assert result["board_boot_id"]


def test_dashboard_scope_presence_is_retained_even_when_devices_are_empty():
    result = evidence(SimpleNamespace(returncode=1, stdout="", stderr=""), present=True)
    assert result["board_device_pids"] == []
    assert result["board_processes"]


def test_dashboard_device_timeout_remains_unknown_without_affecting_launcher_state():
    result = evidence(subprocess.TimeoutExpired("fuser", 5))
    assert result["board_device_pids"] is None
    assert result["trainer_active"] is False
