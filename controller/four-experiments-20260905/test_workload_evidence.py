"""Kernel-identity evidence must not mistake a lock or reused PID for work."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import inference_worker as worker
import v4_observe
import v4_recovery


def test_device_owner_requires_matching_process_incarnation():
    pid=os.getpid()
    ticks=(Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[19]
    process={'pid':pid,'start_ticks':ticks}
    assert worker.process_owns_device([process],[pid]) is True
    assert worker.process_owns_device([{**process,'start_ticks':'wrong'}],[pid]) is False
    assert worker.process_owns_device([process],[]) is False
    assert worker.process_owns_device([process],None) is None


@pytest.mark.parametrize('code,out,err,expected',[
    (0,' 123 456 123','/dev/vfio/0:',[123,456]),
    (1,'','',[]), (1,'','permission denied',None),
    (0,'not-a-pid','',None), (2,'','sudo failed',None)])
def test_device_pid_probe_distinguishes_idle_occupied_and_unknown(tmp_path,monkeypatch,code,out,err,expected):
    for i in range(8):(tmp_path/str(i)).touch()
    monkeypatch.setattr(worker,'Path',lambda value:tmp_path)
    monkeypatch.setattr(worker.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=code,stdout=out,stderr=err))
    assert worker.device_pids('vfio',8)==expected


def test_metadata_worker_sources_are_self_contained():
    for source in (v4_observe.remote_source(),v4_recovery.remote_source()):
        compile(source,'worker-source','exec')
        assert 'def device_pids(' in source and 'def process_owns_device(' in source
