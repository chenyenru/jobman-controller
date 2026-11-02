"""Runs on the eval TPU host: stream the public HF full-state archive once and keep
only the policy weights. No GCS access. The whole archive is hashed while
streaming and must match the published digest, otherwise the extraction is
discarded."""
import hashlib, json, pathlib, shutil, sys, tarfile, time, urllib.request

R = pathlib.Path(__file__).parent
import fcntl
_lock = (R / 'fetch-weights.lock').open('a')
fcntl.flock(_lock, fcntl.LOCK_EX)  # a relaunched fetch waits for, then reuses, one already running
src = json.loads((R / 'checkpoint-source.json').read_text())
member = src['member'].rstrip('/') + '/'
dest = R / 'checkpoint'
done = dest / 'fetch-receipt.json'
if done.exists():
    print(done.read_text()); sys.exit(0)
tmp = R / 'checkpoint.partial'
shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir()
url = 'https://huggingface.co/%s/resolve/%s/%s' % (src['repo'], src['revision'], src['path'])


class Hashing:
    def __init__(self, raw):
        self.raw, self.digest, self.bytes, self.last = raw, hashlib.sha256(), 0, time.time()

    def read(self, n=-1):
        chunk = self.raw.read(n)
        self.digest.update(chunk); self.bytes += len(chunk)
        if time.time() - self.last > 60:
            print('FETCH_PROGRESS bytes=%d of %d' % (self.bytes, src['archive_bytes']), flush=True); self.last = time.time()
        return chunk


kept = 0
with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'rebecca-eval'}), timeout=120) as response:
    stream = Hashing(response)
    with tarfile.open(fileobj=stream, mode='r|') as archive:
        for m in archive:
            name = pathlib.PurePosixPath(m.name)
            if name.is_absolute() or '..' in name.parts or not (m.isfile() or m.isdir()):
                raise RuntimeError('Unsafe archive member: ' + m.name)
            if not (m.name + '/').startswith(member) and not m.name.startswith(member):
                continue
            target = tmp / m.name
            if m.isdir():
                target.mkdir(parents=True, exist_ok=True); continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(m) as f, target.open('wb') as out:
                shutil.copyfileobj(f, out, 1 << 22)
            kept += m.size
    while stream.read(1 << 22):  # hash any trailing bytes after the last member
        pass
digest = stream.digest.hexdigest()
if digest != src['archive_sha256'] or stream.bytes != int(src['archive_bytes']):
    shutil.rmtree(tmp, ignore_errors=True)
    raise RuntimeError('Archive digest mismatch: %s (%d bytes)' % (digest, stream.bytes))
assert (tmp / member / '_METADATA').exists(), 'weights/_METADATA missing'
shutil.rmtree(dest, ignore_errors=True); tmp.rename(dest)
receipt = dict(url=url, archive_sha256=digest, archive_bytes=stream.bytes, extracted=member, extracted_bytes=kept, at=time.time())
done.write_text(json.dumps(receipt, indent=2))
print(json.dumps(receipt))
