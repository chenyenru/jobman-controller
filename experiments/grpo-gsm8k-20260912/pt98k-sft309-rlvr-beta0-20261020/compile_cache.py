"""Regional persistent XLA compile cache for the pt98k RLVR runs (2026-10-22, user: "yes, pursue the cold-start cut").

The attempt's JAX/vLLM compile cache (exec_plan.py: /home/rebecca/grpo-gsm8k-runtime/jax-cache-<run_id>) lives on the
TPU host's disk, which a spot preemption destroys, so every new slice compiled from scratch. This carries it across
slices through ONE object per (code, layout, run) in the same-region bucket:

  gs://rebecca_east5/gemma4-posttraining98k-rlvr/compile-cache/<key>/<run>.tar   (metadata: sha256, entries, source)

restore (prepare_and_run.sh, before the ready barrier, every worker): the controller chose one object for the whole
attempt and pinned its generation, size and sha256 (env GRPO_COMPILE_CACHE). Each worker downloads exactly that
generation, verifies size and sha256, and extracts it into its still-empty attempt cache directory; any failure prints
GRPO_COMPILE_CACHE_FAILED and exits 86, so no worker enters JAX collectives and every host starts with an identical
cache (JAX's multi-host caveat: hosts must not take different cache-hit paths).
publish (controller over SSH, worker 0, after the attempt's first optimizer step): JAX 0.11 writes cache entries only
from process 0, so worker 0's directory is the whole cache. Tar it (skipping files modified in the last minute and
lock files) and create the object once (if_generation_match=0): no overwrite, no listing.

A stale entry cannot be used silently: JAX keys every entry by the HLO, compile options, XLA flags, platform version
and topology, so a mismatch is a miss; the controller's object key also covers the code and layout.
"""
import hashlib
import json
import os
import pathlib
import re
import shutil
import sys
import tarfile
import time

RUNTIME = pathlib.Path('/home/rebecca/grpo-gsm8k-runtime')
BUCKET = 'rebecca_east5'
PREFIX = 'gemma4-posttraining98k-rlvr/compile-cache/'
SCHEMA = 'pt98k-compile-cache-v1'
QUIET_SECONDS = 60


def cache_dir(run_id):
    return RUNTIME / ('jax-cache-' + run_id)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def _bucket():
    from google.cloud import storage
    return storage.Client().bucket(BUCKET)


def _check_region(bucket):
    """Same-region only (AGENTS.md: never copy across regions): the TPU host and the bucket must both be us-east5,
    checked before any byte moves (Codex cold-start review #4)."""
    import urllib.request
    zone = urllib.request.urlopen(urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',
                                                         headers={'Metadata-Flavor': 'Google'}), timeout=10).read().decode().split('/')[-1]
    bucket.reload()
    if zone.rsplit('-', 1)[0] != 'us-east5' or bucket.location.upper() != 'US-EAST5':
        raise RuntimeError('region mismatch: host %s, bucket %s' % (zone, bucket.location))


def _safe_members(archive):
    members = archive.getmembers()
    for m in members:
        parts = pathlib.PurePosixPath(m.name).parts
        if m.name.startswith('/') or '..' in parts or not (m.isfile() or m.isdir()):
            raise IntegrityError('unexpected tar member ' + repr(m.name))
    return members


class IntegrityError(RuntimeError):
    """The artifact itself is wrong (size, sha256, members, location): the controller marks its key bad."""


PER_ATTEMPT = re.compile(r'jax-cache-[0-9a-f]{32}')


def prune(run_id):
    """Remove other attempts' per-attempt cache directories (exec_plan.py's jax-cache-<run_id>) and leftover cache tars
    on this host: the slice is this attempt's alone (idle-verified claim), and each restore would otherwise add a copy
    (Fable cold-start review #4). Shared, non-attempt directories are never touched."""
    removed = 0
    for p in RUNTIME.glob('jax-cache-*'):
        if p.is_dir() and PER_ATTEMPT.fullmatch(p.name) and p.name != 'jax-cache-' + run_id:
            shutil.rmtree(p, ignore_errors=True)
            removed += 1
    for p in list(RUNTIME.glob('compile-cache-*.tar')) + list(RUNTIME.glob('compile-cache-*.tar.part')):
        p.unlink(missing_ok=True)
    return removed


def _download(blob, part, tries=3):
    for attempt in range(tries):
        try:
            blob.download_to_filename(str(part))
            return
        except Exception:  # pylint: disable=broad-except   # transient I/O: retry (Fable cold-start review #3)
            part.unlink(missing_ok=True)
            if attempt == tries - 1:
                raise
            time.sleep(10 * (attempt + 1))


def restore(env=os.environ):
    started = time.time()
    part = None
    try:
        spec = json.loads(env['GRPO_COMPILE_CACHE'])
        run_id = env['GRPO_RUN_ID']
        pruned = prune(run_id)
        if not spec['uri'].startswith('gs://%s/%s' % (BUCKET, PREFIX)):
            raise IntegrityError('compile cache outside gs://%s/%s: %s' % (BUCKET, PREFIX, spec['uri']))
        target = cache_dir(run_id)
        if target.exists() and any(target.iterdir()):
            raise IntegrityError('attempt cache directory is not empty: %s' % target)
        name = spec['uri'][len('gs://%s/' % BUCKET):]
        part = RUNTIME / ('compile-cache-%s.tar.part' % run_id)
        bucket = _bucket()
        _check_region(bucket)
        _download(bucket.blob(name, generation=int(spec['generation'])), part)
        size, digest = part.stat().st_size, sha256_file(part)
        if size != int(spec['size']) or digest != spec['sha256']:
            raise IntegrityError('artifact mismatch: size %d/%s sha256 %s/%s' % (size, spec['size'], digest, spec['sha256']))
        target.mkdir(parents=True, exist_ok=True)
        with tarfile.open(part) as archive:
            members = _safe_members(archive)
            archive.extractall(target, members=members, filter='data')
        part.unlink()
        entries = sum(1 for p in target.rglob('*') if p.is_file())
        print('GRPO_COMPILE_CACHE_RESTORED ' + json.dumps(dict(key=spec['key'], source=spec['source'], generation=spec['generation'],
                                                               entries=entries, bytes=size, seconds=round(time.time() - started, 1),
                                                               pruned=pruned, at=round(time.time()))), flush=True)
        return 0
    except Exception as exc:  # pylint: disable=broad-except
        if part is not None:
            part.unlink(missing_ok=True)
        kind = 'integrity' if isinstance(exc, IntegrityError) else 'io'
        print('GRPO_COMPILE_CACHE_FAILED ' + json.dumps(dict(kind=kind, error=('%s: %s' % (type(exc).__name__, exc))[:500])), flush=True)
        return 86


def publish(run_id, key, run, now=None):
    now = time.time() if now is None else now
    source = cache_dir(run_id)
    files = sorted(p for p in source.rglob('*') if p.is_file() and not p.name.endswith('.lock')
                   and now - p.stat().st_mtime >= QUIET_SECONDS) if source.exists() else []
    if not files:
        return dict(result='EMPTY', cache_dir=str(source))
    tar = RUNTIME / ('compile-cache-%s-%s.tar' % (key, run))
    with tarfile.open(tar, 'w') as archive:
        for p in files:
            archive.add(p, arcname=str(p.relative_to(source)), recursive=False)
    size, digest = tar.stat().st_size, sha256_file(tar)
    bucket = _bucket()
    _check_region(bucket)
    blob = bucket.blob(PREFIX + key + '/' + run + '.tar')
    blob.metadata = dict(sha256=digest, entries=str(len(files)), source_run_id=run_id, schema=SCHEMA, created_at=str(int(now)))
    try:
        from google.api_core import exceptions
        try:
            blob.upload_from_filename(str(tar), if_generation_match=0)   # create once; never overwrite
        except exceptions.PreconditionFailed:
            return dict(result='EXISTS', uri='gs://%s/%s' % (BUCKET, blob.name))
    finally:
        tar.unlink(missing_ok=True)
    return dict(result='PUBLISHED', uri='gs://%s/%s' % (BUCKET, blob.name), generation=blob.generation, sha256=digest,
                bytes=size, entries=len(files))


def count(run_id):
    d = cache_dir(run_id)
    return sum(1 for p in d.rglob('*') if p.is_file() and not p.name.endswith('.lock')) if d.exists() else 0


def main(argv):
    if argv[1:2] == ['prepare']:   # every attempt: prune other attempts' caches; restore only when the controller chose one
        if not os.environ.get('GRPO_COMPILE_CACHE'):
            print('GRPO_COMPILE_CACHE_COLD ' + json.dumps(dict(pruned=prune(os.environ['GRPO_RUN_ID']), at=round(time.time()))), flush=True)
            return 0
        return restore()
    if argv[1:2] == ['restore']:
        return restore()
    if argv[1:2] == ['publish'] and len(argv) == 5:
        print(json.dumps(publish(argv[2], argv[3], argv[4])), flush=True)
        return 0
    print('usage: compile_cache.py prepare | restore | publish <run_id> <key> <run>', file=sys.stderr)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv))
