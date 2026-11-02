"""CPU tests of compile_cache.py (worker side) against an in-memory bucket; nothing touches GCS or a TPU."""
import io
import json
import os
import tarfile
import time

import pytest

import compile_cache as CC
from google.api_core import exceptions


class Blob:
    def __init__(self, store, name, generation=None):
        self.store, self.name, self.want, self.metadata, self.generation = store, name, generation, None, None

    def upload_from_filename(self, path, if_generation_match=None):
        if if_generation_match == 0 and self.name in self.store:
            raise exceptions.PreconditionFailed('exists')
        gen = len(self.store) + 1
        self.store[self.name] = dict(data=open(path, 'rb').read(), generation=gen, metadata=dict(self.metadata or {}))
        self.generation = gen

    def download_to_filename(self, path):
        obj = self.store[self.name]
        assert self.want is None or self.want == obj['generation'], 'generation not pinned'
        open(path, 'wb').write(obj['data'])


class Bucket:
    def __init__(self):
        self.store = {}

    def blob(self, name, generation=None):
        return Blob(self.store, name, generation)


@pytest.fixture
def env(tmp_path, monkeypatch):
    bucket = Bucket()
    monkeypatch.setattr(CC, 'RUNTIME', tmp_path)
    monkeypatch.setattr(CC, '_bucket', lambda: bucket)
    monkeypatch.setattr(CC, '_check_region', lambda b: None)
    src = tmp_path / ('jax-cache-' + 'a' * 32)
    src.mkdir()
    old = time.time() - 600
    for name, data in (('jit_init-123-cache', b'x' * 1000), ('jit_step-456-cache', b'y' * 10), ('jit_init-123-atime', b'1')):
        (src / name).write_bytes(data)
        os.utime(src / name, (old, old))
    (src / 'jit_new-789-cache').write_bytes(b'being written')   # fresh: skipped
    (src / 'x.lock').write_bytes(b'')
    os.utime(src / 'x.lock', (old, old))
    return bucket, src


def spec_for(bucket, out):
    obj = bucket.store[out['uri'].split('gs://rebecca_east5/', 1)[1]]
    return dict(uri=out['uri'], generation=obj['generation'], size=len(obj['data']), sha256=obj['metadata']['sha256'], key='k1', source='B')


def test_publish_then_restore_round_trip(env, capsys):
    bucket, src = env
    out = CC.publish('a' * 32, 'k1', 'B')
    assert out['result'] == 'PUBLISHED' and out['entries'] == 3 and out['uri'].endswith('/compile-cache/k1/B.tar')
    assert CC.publish('a' * 32, 'k1', 'B')['result'] == 'EXISTS'   # created once, never overwritten
    rc = CC.restore(dict(GRPO_COMPILE_CACHE=json.dumps(spec_for(bucket, out)), GRPO_RUN_ID='b' * 32))
    dst = CC.cache_dir('b' * 32)
    assert rc == 0 and sorted(p.name for p in dst.iterdir()) == ['jit_init-123-atime', 'jit_init-123-cache', 'jit_step-456-cache']
    assert (dst / 'jit_init-123-cache').read_bytes() == b'x' * 1000
    assert 'GRPO_COMPILE_CACHE_RESTORED' in capsys.readouterr().out


@pytest.mark.parametrize('break_it', ['sha', 'size', 'nonempty', 'prefix'])
def test_restore_refuses_a_mismatched_artifact(env, capsys, break_it):
    bucket, src = env
    spec = spec_for(bucket, CC.publish('a' * 32, 'k1', 'B'))
    if break_it == 'sha':
        spec['sha256'] = '0' * 64
    elif break_it == 'size':
        spec['size'] += 1
    elif break_it == 'nonempty':
        CC.cache_dir('b' * 32).mkdir()
        (CC.cache_dir('b' * 32) / 'stale').write_bytes(b'z')
    else:
        spec['uri'] = 'gs://rebecca_east5/elsewhere/B.tar'
    rc = CC.restore(dict(GRPO_COMPILE_CACHE=json.dumps(spec), GRPO_RUN_ID='b' * 32))
    assert rc == 86 and 'GRPO_COMPILE_CACHE_FAILED' in capsys.readouterr().out
    if break_it in ('sha', 'size'):
        assert not CC.cache_dir('b' * 32).exists()   # nothing extracted from an unverified artifact


def test_restore_rejects_unsafe_members(env, capsys):
    bucket, _ = env
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode='w') as t:
        info = tarfile.TarInfo('../escape')
        info.size = 1
        t.addfile(info, io.BytesIO(b'e'))
    import hashlib
    data = raw.getvalue()
    bucket.store['gemma4-posttraining98k-rlvr/compile-cache/k1/B.tar'] = dict(data=data, generation=7, metadata={})
    spec = dict(uri='gs://rebecca_east5/gemma4-posttraining98k-rlvr/compile-cache/k1/B.tar', generation=7, size=len(data),
                sha256=hashlib.sha256(data).hexdigest(), key='k1', source='B')
    assert CC.restore(dict(GRPO_COMPILE_CACHE=json.dumps(spec), GRPO_RUN_ID='b' * 32)) == 86
    assert 'unexpected tar member' in capsys.readouterr().out


def test_empty_cache_is_not_published(env):
    _, src = env
    for p in src.iterdir():
        p.unlink()
    assert CC.publish('a' * 32, 'k1', 'B')['result'] == 'EMPTY'


def test_region_mismatch_moves_no_bytes(env, capsys, monkeypatch):
    bucket, _ = env
    spec = spec_for(bucket, CC.publish('a' * 32, 'k1', 'B'))
    def wrong_region(b):
        raise RuntimeError('region mismatch: host europe-west4-a, bucket US-EAST5')
    monkeypatch.setattr(CC, '_check_region', wrong_region)
    monkeypatch.setattr(Blob, 'download_to_filename', lambda self, p: pytest.fail('downloaded before the region check'))
    assert CC.restore(dict(GRPO_COMPILE_CACHE=json.dumps(spec), GRPO_RUN_ID='b' * 32)) == 86
    assert 'region mismatch' in capsys.readouterr().out


def test_prune_keeps_this_attempt_and_shared_dirs(env):
    _, src = env
    other = CC.RUNTIME / ('jax-cache-' + 'c' * 32); other.mkdir(); (other / 'e').write_bytes(b'1')
    shared = CC.RUNTIME / 'jax-cache-gemma-v6e16-production'; shared.mkdir()
    (CC.RUNTIME / 'compile-cache-k1-B.tar').write_bytes(b'left by a killed publish')
    assert CC.prune('a' * 32) == 1
    assert src.exists() and shared.exists() and not other.exists() and not (CC.RUNTIME / 'compile-cache-k1-B.tar').exists()


def test_transient_download_errors_are_retried_then_reported_as_io(env, capsys, monkeypatch):
    bucket, _ = env
    spec = spec_for(bucket, CC.publish('a' * 32, 'k1', 'B'))
    monkeypatch.setattr(CC.time, 'sleep', lambda s: None)
    real, fails = Blob.download_to_filename, [2]
    def flaky(self, path):
        if fails[0]:
            fails[0] -= 1
            open(path, 'wb').write(b'partial')
            raise ConnectionError('503')
        return real(self, path)
    monkeypatch.setattr(Blob, 'download_to_filename', flaky)
    assert CC.restore(dict(GRPO_COMPILE_CACHE=json.dumps(spec), GRPO_RUN_ID='b' * 32)) == 0   # two retries, then success
    monkeypatch.setattr(Blob, 'download_to_filename', lambda self, p: (_ for _ in ()).throw(ConnectionError('503')))
    assert CC.restore(dict(GRPO_COMPILE_CACHE=json.dumps(spec), GRPO_RUN_ID='d' * 32)) == 86
    out = capsys.readouterr().out
    assert '"kind": "io"' in out and not list(CC.RUNTIME.glob('*.part'))


def test_integrity_failures_are_labelled(env, capsys):
    bucket, _ = env
    spec = spec_for(bucket, CC.publish('a' * 32, 'k1', 'B'))
    spec['sha256'] = '0' * 64
    assert CC.restore(dict(GRPO_COMPILE_CACHE=json.dumps(spec), GRPO_RUN_ID='b' * 32)) == 86
    assert '"kind": "integrity"' in capsys.readouterr().out


def test_prepare_without_a_cache_only_prunes(env, capsys, monkeypatch):
    monkeypatch.setattr(CC.sys, 'argv', ['compile_cache.py', 'prepare'])
    monkeypatch.setenv('GRPO_RUN_ID', 'b' * 32)
    monkeypatch.delenv('GRPO_COMPILE_CACHE', raising=False)
    assert CC.main(['compile_cache.py', 'prepare']) == 0 and 'GRPO_COMPILE_CACHE_COLD' in capsys.readouterr().out
