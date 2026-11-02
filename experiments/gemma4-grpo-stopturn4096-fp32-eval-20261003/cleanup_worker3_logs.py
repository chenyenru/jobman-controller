"""One-shot (user 2026-10-03): truncate /var/log/kern.log and /var/log/syslog on zhuangl-v5p-64 worker 3.

healthagent there loops on memcg OOM and writes ~11 GB/h of kernel traces; the user chose periodic log cleanup over
restarting it. Writes a receipt next to this file.
"""
import json,subprocess,time
from pathlib import Path
from jobman.board_probe import _known_host_aliases
KH=Path('/home/rebecca/.ssh/google_compute_known_hosts');OUT=Path(__file__).parent/'worker3-log-cleanups.jsonl'
n=json.loads(subprocess.run(['gcloud','compute','tpus','tpu-vm','describe','zhuangl-v5p-64','--project=vision-mix','--zone=us-central1-a','--format=json'],capture_output=True,text=True,check=True).stdout)
al=_known_host_aliases(n,len(n['networkEndpoints']),KH);e=n['networkEndpoints'][3];ip=e.get('accessConfig',{}).get('externalIp') or e['ipAddress']
cmd="df -B1 --output=avail / | tail -1; sudo -n truncate -s 0 /var/log/kern.log /var/log/syslog; df -B1 --output=avail / | tail -1"
p=subprocess.run(['ssh','-i','/home/rebecca/.ssh/google_compute_engine','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+str(KH),'-o','HostKeyAlias='+al[3],'-o','ConnectTimeout=15','rebecca@'+ip,cmd],capture_output=True,text=True,timeout=120)
v=p.stdout.split()
with OUT.open('a') as f:f.write(json.dumps(dict(at=time.time(),rc=p.returncode,free_before=int(v[0]) if len(v)>1 else None,free_after=int(v[1]) if len(v)>1 else None,stderr=p.stderr[-300:]))+'\n')
