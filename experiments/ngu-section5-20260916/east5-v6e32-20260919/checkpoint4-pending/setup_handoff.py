"""Private, ephemeral NFS handoff on the current TPU; never a durable checkpoint."""
from ops import *
from concurrent.futures import ThreadPoolExecutor
import ipaddress
claim=json.loads((ROOT/'claim.json').read_text());identity,node,_=binding()
ips=[str(ipaddress.ip_address(e['ipAddress'])) for e in node['networkEndpoints']];assert len(ips)==8
share=ROOT/'handoff'
def install(w):
 package='nfs-kernel-server' if w==0 else 'nfs-common'
 ssh('sudo -n apt-get update > /tmp/jobman-handoff-apt-update.log 2>&1',worker=w,timeout=300)
 print(w,ssh('sudo -n env DEBIAN_FRONTEND=noninteractive apt-get install -y '+package+' > /tmp/jobman-handoff-install.log 2>&1',worker=w,timeout=300),flush=True)
with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(install,range(8)))
uid=int(ssh('id -u').strip());gid=int(ssh('id -g').strip())
options=f'rw,sync,no_subtree_check,all_squash,anonuid={uid},anongid={gid}'
line=str(share)+' '+ ' '.join(ip+'('+options+')' for ip in ips)+'\n'
put(ROOT/'handoff.exports',line.encode())
ssh('mkdir -p '+shlex.quote(str(share))+' && chmod 700 '+shlex.quote(str(share))+' && sudo -n install -m 644 '+shlex.quote(str(ROOT/'handoff.exports'))+' /etc/exports.d/jobman-deepscaler.exports && sudo -n systemctl start nfs-server && sudo -n exportfs -ra',timeout=120)
def mount(w):
 if w:
  command='mkdir -p '+shlex.quote(str(share))+' && if ! mountpoint -q '+shlex.quote(str(share))+'; then sudo -n mount -t nfs -o vers=4.2,hard,timeo=100,retrans=2 '+shlex.quote(ips[0]+':'+str(share))+' '+shlex.quote(str(share))+'; fi'
  ssh(command,worker=w,timeout=120)
 code="import pathlib,json;p=pathlib.Path("+repr(str(share/('worker-'+str(w)+'-check.json')))+");p.write_text("+repr(json.dumps({'run_id':claim['run_id'],'worker':w}))+');print(p.read_text())'
 print(w,ssh('python3 -c '+shlex.quote(code),worker=w),flush=True)
with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(mount,range(8)))
code="import pathlib,json;r=pathlib.Path("+repr(str(share))+");v=[json.loads((r/f'worker-{i}-check.json').read_text()) for i in range(8)];assert all(x['run_id']=="+repr(claim['run_id'])+" for x in v);print('ALL_EIGHT_WORKERS_SHARE_HANDOFF')"
print(ssh('python3 -c '+shlex.quote(code)),flush=True)
(ROOT/'handoff-setup.json').write_text(json.dumps(dict(run_id=claim['run_id'],at=time.time(),workers=8,server=ips[0],path=str(share),durable=False)))
