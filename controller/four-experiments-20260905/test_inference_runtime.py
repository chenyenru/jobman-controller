import io
import json
import os
from pathlib import Path
import platform
import shutil
import tarfile
from types import SimpleNamespace

import pytest

import inference_runtime as runtime
import inference_worker as worker


@pytest.mark.parametrize('name',['../../etc/passwd','/home/rebecca/.ssh/id_rsa','home/rebecca/.ssh/id_rsa'])
def test_capsule_cannot_escape_software_roots(name):
    member=tarfile.TarInfo(name)
    with pytest.raises(RuntimeError): runtime.target(member)


def test_capsule_cannot_link_to_credentials():
    member=tarfile.TarInfo(str(runtime.ROOTS[0]/'lib/link').lstrip('/'))
    member.type=tarfile.SYMTYPE;member.linkname='/home/rebecca/.ssh'
    with pytest.raises(RuntimeError): runtime.target(member)


def test_runtime_install_is_integrity_checked_and_preserves_conflicts(tmp_path,monkeypatch):
    software=tmp_path/'software'
    monkeypatch.setattr(runtime,'ROOTS',(software,))
    monkeypatch.setattr(runtime,'LINK',tmp_path/'link')
    monkeypatch.setattr(runtime,'mount_guard',lambda path:None)
    monkeypatch.setattr(worker,'local',lambda path:Path(path).resolve())
    monkeypatch.setattr(shutil,'disk_usage',lambda path:SimpleNamespace(free=20*1024**3))
    archive=tmp_path/'capsule.tar.gz'
    system={'os_release':Path('/etc/os-release').read_text(),'architecture':platform.machine()}
    with tarfile.open(archive,'w:gz') as tar:
        for name,data in [('capsule-system.json',json.dumps(system).encode()),
                          (str(software/'entry.py').lstrip('/'),b'original')]:
            member=tarfile.TarInfo(name);member.size=len(data)
            tar.addfile(member,io.BytesIO(data))
    with pytest.raises(RuntimeError,match='checksum'):
        runtime.install(archive,'0'*64)
    assert not software.exists()
    runtime.install(archive,runtime.digest(archive))
    assert (software/'entry.py').read_bytes()==b'original'
    (software/'entry.py').write_bytes(b'user change')
    with pytest.raises(RuntimeError,match='replace'):
        runtime.install(archive,runtime.digest(archive))
    assert (software/'entry.py').read_bytes()==b'user change'
