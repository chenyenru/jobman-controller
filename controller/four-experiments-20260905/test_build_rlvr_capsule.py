import ast,hashlib,io,tarfile
from pathlib import Path

import build_rlvr_capsule as build


def test_capsule_is_deterministic_explicit_and_has_no_links(tmp_path,monkeypatch):
    repo=tmp_path/'repo'
    for relative in build.FILES:
        path=repo/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(relative)
    first=build.capsule(repo);second=build.capsule(repo)
    assert first==second
    with tarfile.open(fileobj=io.BytesIO(first),mode='r:gz') as archive:
        assert [m.name for m in archive.getmembers()]==['AfterPretraining/'+name for name in build.FILES]
        assert all(m.isfile() and not (m.issym() or m.islnk()) for m in archive.getmembers())


def test_capsule_contains_every_dynamically_loaded_runtime_contract():
    tree=ast.parse((build.REPO/'posttraining/rlvr/test/check_runtime.py').read_text())
    modules={node.value for node in ast.walk(tree) if isinstance(node,ast.Constant)
             and isinstance(node.value,str) and node.value.startswith('posttraining.rlvr.test.test_')}
    required={module.replace('.','/')+'.py' for module in modules}
    assert required
    assert required<=set(build.FILES)
    with tarfile.open(fileobj=io.BytesIO(build.capsule()),mode='r:gz') as archive:
        members={member.name.removeprefix('AfterPretraining/') for member in archive.getmembers()}
    assert required<=members
