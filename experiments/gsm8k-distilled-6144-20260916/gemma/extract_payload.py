"""Install only sealed SFT payload files; no runtime, credentials or launch."""
import fcntl,hashlib,json,os,tarfile,tempfile
from pathlib import Path

def regular_path(path):
    if path.resolve()!=path:raise ValueError('Symlink or noncanonical destination')

def extract(archive, root, digest, manifest_digest, allowed):
    archive,root=Path(archive),Path(root)
    regular_path(archive);regular_path(root)
    if archive.stat().st_size>64*1024**2 or hashlib.sha256(archive.read_bytes()).hexdigest()!=digest:
        raise ValueError('Archive checksum or size mismatch')
    with tarfile.open(archive) as tar:
        members=tar.getmembers();names=[m.name for m in members]
        if names!=[*allowed,'payload-manifest.json'] or any(not m.isfile() for m in members):
            raise ValueError('Unexpected members or nonregular archive entry')
        if any(Path(n).is_absolute() or '..' in Path(n).parts for n in names):raise ValueError('Unsafe path')
        content={m.name:tar.extractfile(m).read() for m in members}
    if hashlib.sha256(content['payload-manifest.json']).hexdigest()!=manifest_digest:raise ValueError('Manifest mismatch')
    manifest=json.loads(content['payload-manifest.json'])
    if set(manifest['files'])!=set(allowed):raise ValueError('Manifest membership mismatch')
    for name in allowed:
        record=manifest['files'][name];raw=content[name]
        if len(raw)!=record['bytes'] or hashlib.sha256(raw).hexdigest()!=record['sha256']:raise ValueError('Member checksum mismatch')
    root.mkdir(parents=True,exist_ok=True)
    lockpath=root/'worker-launch.lock';regular_path(lockpath)
    with lockpath.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # Check every destination before publishing any payload file.
        for name,raw in content.items():
            path=root/name;regular_path(path)
            if path.exists() and (not path.is_file() or path.read_bytes()!=raw):raise ValueError('Existing payload differs: '+name)
        for name,raw in content.items():
            path=root/name
            if path.exists():continue
            path.parent.mkdir(parents=True,exist_ok=True);regular_path(path)
            fd,tmp=tempfile.mkstemp(prefix='.sft-stage-',dir=path.parent)
            try:
                with os.fdopen(fd,'wb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
                os.link(tmp,path) # create-only; a competing writer cannot be overwritten
                directory=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
                try:os.fsync(directory)
                finally:os.close(directory)
            finally:os.unlink(tmp)
        for name,raw in content.items():
            if (root/name).read_bytes()!=raw:raise ValueError('Post-install verification failed')
    return {'state':'PAYLOAD_EXTRACTED_RUNTIME_NOT_INSTALLED','manifest_sha256':manifest_digest,'archive_sha256':digest,'file_count':len(allowed)}
