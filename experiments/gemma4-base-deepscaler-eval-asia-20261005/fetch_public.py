"""Run on a TPU host: fetch large staging inputs from their public sources and verify them (2026-10-08).

Replaces streaming ~190 MB per host from the us-east5 controller (inter-region egress). MaxText comes from the pinned GitHub
commit and must match the controller's tree digest exactly; uv and the tokenizer must match the controller's sha256. Anything
that fails is reported, and the controller then streams that item as before. Downloads into the host are free.
Reads public-sources.json on stdin; prints a JSON receipt.
"""
import hashlib, json, os, shutil, subprocess, sys, tarfile, tempfile, urllib.request


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def tree(root, skip=('.git', '__pycache__')):
    h = hashlib.sha256(); n = 0
    for dp, dn, fn in os.walk(root):
        dn[:] = sorted(d for d in dn if d not in skip)
        for f in sorted(fn):
            p = os.path.join(dp, f); rel = os.path.relpath(p, root)
            if os.path.islink(p): h.update(b'L ' + rel.encode() + b' ' + os.readlink(p).encode() + b'\n')
            else: h.update(b'F ' + rel.encode() + b' ' + sha(p).encode() + b'\n')
            n += 1
    return h.hexdigest(), n


def get(url, path, tries=4):
    last = None
    for _ in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(path, 'wb') as f: shutil.copyfileobj(r, f)
            return
        except Exception as e: last = e
    raise RuntimeError(f'download failed: {url}: {last}')


def maxtext(m, tmp):
    if os.path.isdir(m['dest']) and tree(m['dest']) == (m['tree_sha256'], m['files']): return 'present'
    arc = os.path.join(tmp, 'maxtext.tgz'); get(m['url'], arc)
    with tarfile.open(arc) as t:
        try: t.extractall(tmp, filter='data')
        except TypeError: t.extractall(tmp)  # host Python without PEP 706; the tree digest below still verifies every file
    src = os.path.join(tmp, m['top'])
    got = tree(src)
    if got != (m['tree_sha256'], m['files']): raise RuntimeError(f'maxtext tree differs: {got}')
    if os.path.exists(m['dest']): shutil.rmtree(m['dest'])
    os.makedirs(os.path.dirname(m['dest']), exist_ok=True); shutil.move(src, m['dest'])
    return 'fetched'


def uv(m, tmp):
    if os.path.isfile(m['dest']) and sha(m['dest']) == m['sha256']: return 'present'
    arc = os.path.join(tmp, 'uv.tgz'); get(m['url'], arc)
    if sha(arc) != m['archive_sha256']: raise RuntimeError('uv archive sha256 differs')
    with tarfile.open(arc) as t: data = t.extractfile(m['member']).read()
    if hashlib.sha256(data).hexdigest() != m['sha256']: raise RuntimeError('uv binary sha256 differs')
    os.makedirs(os.path.dirname(m['dest']), exist_ok=True)
    with open(m['dest'] + '.tmp', 'wb') as f: f.write(data)
    os.chmod(m['dest'] + '.tmp', 0o755); os.replace(m['dest'] + '.tmp', m['dest'])
    return 'fetched'


def tokenizer(items, tmp):
    out = []
    for m in items:
        if os.path.isfile(m['dest']) and sha(m['dest']) == m['sha256']: out.append('present'); continue
        p = os.path.join(tmp, os.path.basename(m['dest'])); get(m['url'], p)
        if sha(p) != m['sha256']: raise RuntimeError(f"tokenizer file differs: {m['dest']}")
        os.makedirs(os.path.dirname(m['dest']), exist_ok=True); shutil.move(p, m['dest']); out.append('fetched')
    return ','.join(out)


if __name__ == '__main__':
    manifest = json.load(sys.stdin); receipt = {}
    for name, fn in (('maxtext', maxtext), ('uv', uv), ('tokenizer', tokenizer)):
        with tempfile.TemporaryDirectory(dir=os.path.expanduser('~')) as tmp:
            try: receipt[name] = dict(ok=True, state=fn(manifest[name], tmp))
            except Exception as e: receipt[name] = dict(ok=False, error=str(e)[:500])
    print(json.dumps(receipt))
