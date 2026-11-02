"""Install a sealed standalone interpreter without replacing existing content."""
import hashlib,os,shutil,tarfile,tempfile
from pathlib import Path,PurePosixPath

def install(archive,destination,sha256):
    archive,destination=Path(archive),Path(destination)
    if archive.resolve()!=archive or destination.resolve()!=destination:raise ValueError('Noncanonical interpreter path')
    if archive.stat().st_size>64*1024**2 or hashlib.sha256(archive.read_bytes()).hexdigest()!=sha256:raise ValueError('Interpreter checksum differs')
    with tarfile.open(archive,'r:gz') as tar:
        members=tar.getmembers();names=[m.name for m in members]
        if len(members)>10000 or len(names)!=len(set(names)) or sum(m.size for m in members)>512*1024**2:raise ValueError('Archive bounds or duplicates')
        for m in members:
            parts=PurePosixPath(m.name).parts
            if not parts or parts[0]!='python' or '..' in parts or PurePosixPath(m.name).is_absolute() or not(m.isfile() or m.isdir()):raise ValueError('Unsafe interpreter member')
        if 'python/bin/python3.12' not in names:raise ValueError('Interpreter executable absent')
        if destination.exists():
            for m in members:
                path=destination/m.name
                if path.resolve()!=path:raise ValueError('Installed interpreter symlink')
                if m.isdir():
                    if not path.is_dir():raise ValueError('Installed directory differs')
                elif not path.is_file() or hashlib.sha256(path.read_bytes()).digest()!=hashlib.sha256(tar.extractfile(m).read()).digest():raise ValueError('Installed interpreter differs')
            return str(destination/'python/bin/python3.12')
        destination.parent.mkdir(parents=True,exist_ok=True)
        temp=Path(tempfile.mkdtemp(prefix='.python-install-',dir=destination.parent))
        try:
            for m in members:
                path=temp/m.name
                if m.isdir():path.mkdir(parents=True,exist_ok=True)
                else:
                    path.parent.mkdir(parents=True,exist_ok=True)
                    with path.open('xb') as f:f.write(tar.extractfile(m).read());f.flush();os.fsync(f.fileno())
                    path.chmod(m.mode&0o777)
            # Caller holds the worker lock; never replace another installation.
            if destination.exists():raise ValueError('Concurrent interpreter installation')
            temp.rename(destination)
        finally:
            if temp.exists():shutil.rmtree(temp)
    return str(destination/'python/bin/python3.12')
