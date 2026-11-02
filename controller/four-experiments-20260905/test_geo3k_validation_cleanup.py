import json
from types import SimpleNamespace

import pytest

import geo3k_validation_cleanup as cleanup


@pytest.fixture
def saved(tmp_path, monkeypatch):
    receipt = dict(object='qwen3vl-geo3k/validation-v6e8-20260907/checkpoint-000002.tar',
                   step=2, region='us-east5', generation='123', sha256='a'*64,
                   checkpoint_commit_timestamp_nsecs=1234)
    metadata = dict(commit_timestamp_nsecs=1234, custom_metadata={'total_updates':2})
    (tmp_path/'latest-durable-checkpoint.json').write_text(json.dumps(receipt))
    for path in (tmp_path/'source'/'1', tmp_path/'source'/'2', tmp_path/'restored'/'2'):
        path.mkdir(parents=True)
        (path/'_CHECKPOINT_METADATA').write_text(json.dumps(metadata))
    monkeypatch.setattr(cleanup, 'WORK', tmp_path)
    monkeypatch.setattr(cleanup, 'local_disk', lambda p: None)
    bucket = SimpleNamespace(blob=lambda p: SimpleNamespace(download_as_bytes=lambda: json.dumps(receipt).encode()),
                             get_blob=lambda p: SimpleNamespace(generation=123, metadata={'sha256':'a'*64}))
    monkeypatch.setattr(cleanup, 'checked_bucket', lambda *a: (bucket,'us-east5'))
    return tmp_path, receipt


def test_cleanup_keeps_verified_restored_copy(saved):
    path, receipt = saved
    assert len(cleanup.cleanup(None)['removed']) == 2
    assert (path/'restored'/'2'/'_CHECKPOINT_METADATA').is_file()
    assert cleanup.cleanup(None)['removed'] == []


def test_incomplete_restore_keeps_all_sources(saved):
    path, receipt = saved
    (path/'restored'/'restore-000002.tar').touch()
    with pytest.raises(ValueError, match='progress'):
        cleanup.cleanup(None)
    assert (path/'source'/'1').is_dir() and (path/'source'/'2').is_dir()


def test_mismatched_restore_never_cleans(saved):
    path, receipt = saved
    (path/'restored'/'2'/'_CHECKPOINT_METADATA').write_text('{}')
    with pytest.raises(ValueError, match='mismatch'):
        cleanup.cleanup(None)
    assert (path/'source'/'2').is_dir()
