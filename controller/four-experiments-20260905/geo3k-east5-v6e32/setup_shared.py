"""Private, same-slice NFS staging for multi-host Orbax; no regional relay."""
import ipaddress
import inspect
import json
from pathlib import Path
import shlex
import subprocess
from deploy import TPU, FLAGS, ROOT, ssh


def ensure_package(package):
    """Do not occupy the fleet lock while another package manager is working."""
    if package not in {'nfs-common', 'nfs-kernel-server'}:
        raise ValueError('Unsupported NFS dependency')
    query = ['dpkg-query', '-W', '-f=${Status}', package]
    state = subprocess.run(query, capture_output=True, text=True, timeout=10)
    if state.returncode == 0 and state.stdout.strip() == 'install ok installed':
        return {'package': package, 'state': 'READY', 'already_installed': True}
    if state.returncode not in (0, 1):
        return {'package': package, 'state': 'BLOCKED_DEPENDENCY',
                'reason': 'Package database observation failed; no installer started'}
    # fuser conservatively detects open package lock files. We never unlink
    # locks, signal their owners, or try to emulate apt's fcntl locking.
    paths = []
    for name in ('/var/lib/dpkg/lock', '/var/lib/dpkg/lock-frontend',
                 '/var/cache/apt/archives/lock'):
        try:
            Path(name).stat()
        except FileNotFoundError:
            continue
        except OSError:
            return {'package': package, 'state': 'BLOCKED_DEPENDENCY',
                    'reason': 'Package lock visibility unknown; no installer started'}
        paths.append(name)
    if paths:
        locks = subprocess.run(['sudo', '-n', 'fuser', *paths],
                               capture_output=True, text=True, timeout=10)
        if locks.returncode != 1 or locks.stdout.strip() or locks.stderr.strip():
            return {'package': package, 'state': 'BLOCKED_DEPENDENCY',
                    'reason': 'Package manager busy or lock ownership unknown; retry existing claim later'}
    # A new updater can acquire a lock after the observation above. Let apt
    # arbitrate that race itself, but wait only five seconds, not ten minutes.
    result = subprocess.run(['sudo', '-n', 'env', 'DEBIAN_FRONTEND=noninteractive',
        'apt-get', '-o', 'DPkg::Lock::Timeout=5', 'install', '-y', '-qq', package])
    if result.returncode:
        return {'package': package, 'state': 'BLOCKED_DEPENDENCY',
                'reason': 'Dependency installation did not complete; retry existing claim later',
                'installer_returncode': result.returncode}
    verified = subprocess.run(query, capture_output=True, text=True, timeout=10)
    if verified.returncode or verified.stdout.strip() != 'install ok installed':
        return {'package': package, 'state': 'BLOCKED_DEPENDENCY',
                'reason': 'Installed package status is not verified'}
    return {'package': package, 'state': 'READY', 'already_installed': False}


def package_command(package):
    source = ('import json,subprocess\nfrom pathlib import Path\n'
              + inspect.getsource(ensure_package)
              + '\ntry:\n result=ensure_package(' + repr(package) + ')\n'
              + 'except (OSError,subprocess.TimeoutExpired):\n'
              + ' result=dict(package=' + repr(package) + ',state="BLOCKED_DEPENDENCY",'
                'reason="Package readiness observation unavailable; retry existing claim later")\n'
              + 'print("NFS_DEPENDENCY="+json.dumps(result),flush=True)\n'
              + 'raise SystemExit(0 if result["state"]=="READY" else 75)\n')
    return 'python3 -c ' + shlex.quote(source)


def setup(tpu=TPU, zone='us-east5-b', accelerator='v6e-32'):
    # Parameterized for the fleet adapter. Every caller must freshly verify
    # all worker devices are idle before invoking this preparation operation.
    if zone not in {'us-east5-a','us-east5-b','asia-northeast1-b'}:
        raise ValueError('Unsupported same-slice training zone')
    expected_workers = {'v5p-16': 2, 'v5p-128': 16, 'v6e-32': 8}.get(accelerator)
    if expected_workers is None:
        raise ValueError('Unsupported multihost accelerator')
    flags = ['--project=vision-mix','--zone='+zone]
    def ssh(command,worker='all',**kwargs):
        # Captured output is required for actionable controller diagnostics;
        # CalledProcessError otherwise renders the enormous remote command and
        # truncates the worker's actual dependency/NFS failure.
        kwargs.setdefault('capture_output', True)
        kwargs.setdefault('text', True)
        return subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',tpu,*flags,
            '--worker='+str(worker),'--command='+command],check=True,timeout=700,**kwargs)
    info=json.loads(subprocess.check_output(['gcloud','compute','tpus','tpu-vm','describe',tpu,*flags,'--format=json'],text=True,timeout=40))
    assert info['state']=='READY' and info['acceleratorType']==accelerator
    ips=[e['ipAddress'] for e in info['networkEndpoints']]
    assert len(ips)==expected_workers and len(set(ips))==expected_workers and all(ipaddress.ip_address(ip).is_private for ip in ips)
    guard = "import urllib.request; r=urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'}); assert urllib.request.urlopen(r,timeout=10).read().decode().endswith("+repr('/'+zone)+")"
    ssh('python3 -c '+shlex.quote(guard))
    shared=ROOT+'/shared'
    identities=ssh("python3 -c 'import os; print(os.getuid(),os.getgid())'",worker=0,capture_output=True,text=True)
    uid,gid=map(int,identities.stdout.strip().splitlines()[-1].split())
    assert uid>0 and gid>0
    previous=shared+' '+ ' '.join(ip+'(rw,sync,no_subtree_check,root_squash)' for ip in ips)+'\n'
    # TPU account numeric IDs differ across workers. Map only this slice's
    # allowlisted clients to the unprivileged owner of this one export.
    options=f'(rw,sync,no_subtree_check,all_squash,anonuid={uid},anongid={gid})'
    exports=shared+' '+ ' '.join(ip+options for ip in ips)+'\n'
    ssh(package_command('nfs-common'))
    ssh(package_command('nfs-kernel-server'),worker=0)
    code=f'''
from pathlib import Path
import subprocess
root=Path({shared!r})
assert subprocess.check_output(['findmnt','-T',str(root.parent),'-n','-o','FSTYPE'],text=True).strip() in {{'ext4','xfs','btrfs'}}
root.mkdir(exist_ok=True,mode=0o700)
config=Path('/etc/exports.d/jobman-geo3k-east5-v6e32.exports')
data={exports!r}
if config.exists():
    assert config.read_text() in (data,{previous!r}), 'Unrecognized export; refusing overwrite'
if not config.exists() or config.read_text()!=data:
    subprocess.run(['sudo','-n','mkdir','-p','/etc/exports.d'],check=True)
    temp=Path({ROOT!r})/'nfs-export-request'
    temp.write_text(data)
    subprocess.run(['sudo','-n','install','-m','0644',str(temp),str(config)],check=True)
subprocess.run(['sudo','-n','systemctl','enable','--now','nfs-kernel-server'],check=True)
subprocess.run(['sudo','-n','exportfs','-ra'],check=True)
print('PRIVATE_NFS_SERVER_READY')
'''
    ssh('python3 -c '+shlex.quote(code),worker=0)
    for worker in range(1,expected_workers):
        code=f'''
from pathlib import Path
import subprocess
path=Path({shared!r})
path.mkdir(exist_ok=True,mode=0o700)
if not subprocess.run(['mountpoint','-q',str(path)]).returncode:
    assert subprocess.check_output(['findmnt','-T',str(path),'-n','-o','SOURCE'],text=True).strip()=={ips[0]+':'+shared!r}
else:
    # This freshly created task directory must be empty before mounting.
    assert not any(path.iterdir()), 'Refusing to cover existing local data'
    subprocess.run(['sudo','-n','mount','-t','nfs4','-o','rw,hard,vers=4.2,nosuid,nodev',
                    {ips[0]+':'+shared!r},str(path)],check=True)
(path/{'worker-'+str(worker)+'.ready'!r}).write_text({ips[worker]!r})
print('SHARED_CHECKPOINT_FILESYSTEM_READY worker={worker}')
'''
        ssh('python3 -c '+shlex.quote(code),worker=worker)
    print(json.dumps({'checkpoint_server':ips[0],'shared':shared,'workers':expected_workers}),flush=True)


def main():
    setup()


if __name__=='__main__':main()
