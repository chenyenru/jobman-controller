"""Controller inspection must remain bounded and avoid unsafe log reads."""
import ast
import os
from pathlib import Path
import stat

import pytest

import launch_posttraining98k_sft as launcher


def reader():
    tree = ast.parse(launcher.REMOTE_PROBE)
    definition = next(node for node in tree.body
                      if isinstance(node, ast.FunctionDef) and node.name == 'bounded_scope_log')
    namespace = {'os': os, 'stat': stat}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), '<bounded-scope-log>', 'exec'), namespace)
    return namespace['bounded_scope_log']


def test_scope_log_capture_is_bounded_and_does_not_discover_paths(tmp_path, monkeypatch):
    path = tmp_path / 'scope-0.log'
    path.write_text('old log\n' * 10000 + 'optimizer_step=17\n')
    monkeypatch.setattr(Path, 'glob', lambda *a, **kw: pytest.fail('Never discover worker logs'))
    monkeypatch.setattr(Path, 'iterdir', lambda *a, **kw: pytest.fail('Never discover worker logs'))
    result = reader()(path)
    assert len(result.encode()) <= 8192
    assert result.endswith('optimizer_step=17\n')
    assert reader()(tmp_path / 'absent.log') is None


@pytest.mark.parametrize('kind', ['symlink', 'fifo', 'directory'])
def test_scope_log_capture_rejects_unsafe_files_without_blocking(tmp_path, kind):
    path = tmp_path / 'scope-0.log'
    if kind == 'symlink':
        secret = tmp_path / 'private'
        secret.write_text('private sentinel')
        path.symlink_to(secret)
    elif kind == 'fifo':
        os.mkfifo(path)
    else:
        path.mkdir()
    assert reader()(path) is None
