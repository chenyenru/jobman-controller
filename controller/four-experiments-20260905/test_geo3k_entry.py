import ast
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_multihost_local_archive_is_rejected_before_save_or_upload():
    source=Path(__file__).with_name('geo3k_entry.py')
    tree=ast.parse(source.read_text())
    fn=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='save_and_publish')
    calls=[]
    namespace={'jax':SimpleNamespace(process_count=lambda:8),
               'save':lambda *a,**k:calls.append('save')}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),'exec'),namespace)
    with pytest.raises(RuntimeError,match='one host only'):
        namespace['save_and_publish'](None,step=4)
    assert not calls
