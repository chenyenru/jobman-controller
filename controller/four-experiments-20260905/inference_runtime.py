"""Immutable same-region local-disk runtime capsule; never reads GCS mounts."""
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tarfile

ROOTS = tuple(Path(p) for p in (
    '/home/rebecca/.venvs/posttraining8k-sft',
    '/home/rebecca/olmo3-base-tailsft-olmes-20260901/code',
    '/home/rebecca/olmo3-base-tailsft-olmes-20260901/runtime',
    '/home/rebecca/olmo3-base-math500-20260831/venv',
    '/home/rebecca/.local/share/uv/python/cpython-3.12.14-linux-x86_64-gnu',
))
LINK = Path('/home/rebecca/olmo3-base-tailsft-olmes-20260901/venv')
PYTHON_ALIAS = Path('/home/rebecca/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu')
SKIP = {'.git','__pycache__','.cache','.pytest_cache'}


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def permitted(path):
    return any(path==r or path.is_relative_to(r) for r in (*ROOTS, LINK, PYTHON_ALIAS))


def target(member):
    name=Path(member.name)
    if name.is_absolute() or '..' in name.parts:
        raise RuntimeError('unsafe capsule path')
    result=Path('/')/name
    if not permitted(result) or not (member.isfile() or member.isdir() or member.issym()):
        raise RuntimeError('unapproved capsule member: '+str(result))
    if member.issym():
        linked=Path(os.path.normpath(result.parent/member.linkname))
        if not permitted(linked) and not any(linked.is_relative_to(p) for p in ('/usr','/lib','/lib64')):
            raise RuntimeError('unapproved runtime symlink: '+str(result)+' -> '+str(linked))
    return result


def mount_guard(root):
    """Reject nested mounts before walking a software tree, not after a read."""
    from inference_worker import local
    local(root)
    resolved=Path(root).resolve()
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        point=Path(line.split()[4].replace('\\040',' '))
        if point.is_relative_to(resolved) and point!=resolved:
            raise RuntimeError('nested mount refused in runtime tree: '+str(point))


def capture(output):
    from inference_worker import local, immutable
    import shutil
    output=local(output)
    if output.exists():
        return {'path':str(output),'sha256':digest(output),'bytes':output.stat().st_size}
    if shutil.disk_usage(output.parent).free<12*1024**3:
        raise RuntimeError('insufficient local disk for runtime capsule')
    for root in ROOTS:
        if root.is_symlink() or not root.is_dir():
            raise RuntimeError('unexpected runtime root: '+str(root))
        mount_guard(root)
    if not LINK.is_symlink() or LINK.resolve()!=ROOTS[3]:
        raise RuntimeError('unexpected legacy runtime link')
    if not PYTHON_ALIAS.is_symlink() or PYTHON_ALIAS.resolve()!=ROOTS[4]:
        raise RuntimeError('unexpected pinned Python alias')
    # Validate every symlink before spending time compressing the environment.
    # Mount guards above ensure this one-time software walk stays local.
    for root in ROOTS:
        for directory,dirs,files in os.walk(root,followlinks=False):
            dirs[:]=[name for name in dirs if name not in SKIP]
            for name in dirs+files:
                path=Path(directory)/name
                if path.is_symlink():
                    info=tarfile.TarInfo(str(path).lstrip('/'))
                    info.type=tarfile.SYMTYPE;info.linkname=os.readlink(path)
                    target(info)
    def check(info):
        if any(part in SKIP for part in Path(info.name).parts): return None
        if info.islnk():
            # uv can hard-link packages across the two environment trees.
            # Store independent regular files, not archive link dependencies.
            info.type=tarfile.REGTYPE
            info.linkname=''
            info.size=(Path('/')/info.name).stat().st_size
        target(info)
        # No devices, sockets, credentials directories, or mounted datasets.
        return info
    temporary=output.with_suffix(output.suffix+'.partial')
    # Capture is invoked once under its own local flock. A previous incomplete
    # temporary archive is not published and is safe to replace.
    with tarfile.open(temporary,'w:gz',compresslevel=1,dereference=False) as tar:
        for root in (*ROOTS,LINK,PYTHON_ALIAS):
            tar.add(root,arcname=str(root).lstrip('/'),filter=check)
        metadata=json.dumps({'os_release':Path('/etc/os-release').read_text(),
                             'architecture':platform.machine()},sort_keys=True).encode()
        import io
        info=tarfile.TarInfo('capsule-system.json');info.size=len(metadata)
        tar.addfile(info,io.BytesIO(metadata))
    with temporary.open('rb') as f: os.fsync(f.fileno())
    os.link(temporary,output);temporary.unlink()
    return {'path':str(output),'sha256':digest(output),'bytes':output.stat().st_size}


def install(archive, sha256):
    """Caller holds the TPU and evaluator locks. Never overwrite local files."""
    from inference_worker import local, immutable
    import shutil
    archive=local(archive)
    if digest(archive)!=sha256:
        raise RuntimeError('runtime capsule checksum mismatch')
    for root in ROOTS: mount_guard(root)
    with tarfile.open(archive,'r:gz') as tar:
        members=tar.getmembers()
        if len({m.name for m in members})!=len(members):
            raise RuntimeError('duplicate runtime capsule names')
        system=json.load(tar.extractfile('capsule-system.json'))
        if system!={'os_release':Path('/etc/os-release').read_text(),'architecture':platform.machine()}:
            raise RuntimeError('runtime capsule OS/architecture mismatch')
        needed=sum(m.size for m in members if m.isfile())
        if shutil.disk_usage(archive.parent).free<needed+4*1024**3:
            raise RuntimeError('insufficient local disk to install runtime')
        for member in members:
            if member.name!='capsule-system.json': target(member)
        for member in members:
            if member.name=='capsule-system.json': continue
            path=target(member)
            # Reject traversal through an existing link to another tree.
            for parent in path.parents:
                if parent==Path('/'): break
                if parent.is_symlink(): raise RuntimeError('symlink ancestor in runtime destination')
            if member.isdir():
                path.mkdir(parents=True,exist_ok=True)
            elif member.issym():
                path.parent.mkdir(parents=True,exist_ok=True)
                if os.path.lexists(path):
                    if not path.is_symlink() or os.readlink(path)!=member.linkname:
                        raise RuntimeError('existing runtime symlink conflict')
                else: path.symlink_to(member.linkname)
            else:
                if path.is_symlink(): raise RuntimeError('runtime file is a symlink')
                immutable(path,tar.extractfile(member).read())
                os.chmod(path,member.mode & 0o777)
    immutable(archive.parent/('runtime-installed-'+sha256+'.json'),json.dumps(system).encode())
