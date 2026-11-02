"""Temporary same-slice export authorized by the user's renewed start request."""
from control import *
import ipaddress,time
info=json.loads((ROOT/'cloud.json').read_text());ips=[e['ipAddress'] for e in info['networkEndpoints']]
assert len(ips)==8 and len(set(ips))==8 and all(ipaddress.ip_address(ip).is_private for ip in ips)
# No export configuration files and no service enable operation.
r=ssh(0,'sudo -n env DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=5 install -y -qq nfs-kernel-server',180)
print(r.stdout[-1000:],r.stderr[-1000:]);r.check_returncode()
r=ssh(0,'id -u; id -g');r.check_returncode();uid,gid=map(int,r.stdout.split());assert uid>0 and gid>0
shared=str(ROOT/'shared');options=f'rw,sync,no_subtree_check,all_squash,anonuid={uid},anongid={gid}'
code=f'''
from pathlib import Path
import subprocess,json,time
root=Path({shared!r});root.mkdir(exist_ok=True,mode=0o700)
assert subprocess.check_output(['findmnt','-T',str(root),'-n','-o','FSTYPE'],text=True).strip() in {{'ext4','xfs','btrfs'}}
subprocess.run(['sudo','-n','systemctl','start','nfs-kernel-server'],check=True)
for ip in {ips[1:]!r}:
 subprocess.run(['sudo','-n','exportfs','-i','-o',{options!r},ip+':'+str(root)],check=True)
Path({str(ROOT/'temporary-export.json')!r}).write_text(json.dumps(dict(directory=str(root),clients={ips[1:]!r},options={options!r},created_at=time.time(),persistent=False)))
'''
r=ssh(0,'python3 -c '+shlex.quote(code));print(r.stdout,r.stderr);r.check_returncode()
def command(i):
 if i==0:return 'true'
 code=f'''
from pathlib import Path
import subprocess
path=Path({shared!r});path.mkdir(exist_ok=True,mode=0o700)
if subprocess.run(['mountpoint','-q',str(path)]).returncode==0:
 assert subprocess.check_output(['findmnt','-T',str(path),'-n','-o','SOURCE'],text=True).strip()=={ips[0]+':'+shared!r}
else:
 assert not any(path.iterdir()),'Refusing to cover local data'
 subprocess.run(['sudo','-n','mount','-t','nfs4','-o','rw,hard,vers=4.2,nosuid,nodev',{ips[0]+':'+shared!r},str(path)],check=True,timeout=45)
(path/{'worker-'+str(i)+'.ready'!r}).write_text({ips[i]!r})
'''
 return 'python3 -c '+shlex.quote(code)
for i,r in enumerate(parallel(command,60)):
 print(i,r.returncode,r.stdout,r.stderr);r.check_returncode()
(ROOT/'storage-authorized.json').write_text(json.dumps(dict(authorization='User: start the training, following explicit temporary same-slice NFS approval request',at=time.time(),directory=shared,clients=ips[1:],persistent_export=False)))
print('TEMPORARY SHARED STAGING READY; DURABILITY IS REGIONAL GCS')
