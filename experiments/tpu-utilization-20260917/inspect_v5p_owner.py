import concurrent.futures,json,shlex,subprocess,sys,time
from pathlib import Path
from jobman.database import Database
from jobman.board_probe import _known_host_aliases
sys.path.insert(0,'/home/rebecca/controller/four-experiments-20260905')
from board_cloud_reader import ExactTpuReader
root=Path('/home/rebecca/tpu-utilization-20260917');identity=json.loads((root/'v5p16-trust/identity.json').read_text())
assert Database().resource_observation_identity('olmo31-aime24-v5p16-x4-20260905-r1:3')==identity
node=ExactTpuReader().describe(identity)
assert str(node['id'])=='2998892197348763707' and node['createTime']=='2026-09-17T04:14:33.902031788Z'
assert node['state']=='READY' and len(node['networkEndpoints'])==2
hosts=Path('/home/rebecca/.ssh/google_compute_known_hosts');aliases=_known_host_aliases(node,2,hosts)
script='''import json,pathlib,os
out=[]
for pid in PIDS:
 p=pathlib.Path('/proc')/str(pid)
 if not p.exists():out.append({'pid':pid,'state':'absent'});continue
 try:
  args=(p/'cmdline').read_bytes().split(b'\\0')
  scripts=[a.decode('utf-8','replace') for a in args if a.endswith(b'.py') and len(a)<400]
  status=(p/'status').read_text().splitlines()
  out.append({'pid':pid,'exe':os.readlink(p/'exe'),'cwd':os.readlink(p/'cwd'),'script_paths':scripts,'status':[s for s in status if s.startswith(('Name:','State:','PPid:','Uid:'))],'start_ticks':(p/'stat').read_text().rsplit(')',1)[1].split()[19]})
 except OSError as e:out.append({'pid':pid,'error_type':type(e).__name__})
print(json.dumps({'observed_at':__import__('time').time(),'processes':out}))
'''
def read(i):
 e=node['networkEndpoints'][i];ip=e.get('accessConfig',{}).get('externalIp') or e['ipAddress']
 command=['ssh','-i','/home/rebecca/.ssh/google_compute_engine','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','UpdateHostKeys=no','-o','IdentitiesOnly=yes','-o','UserKnownHostsFile='+str(hosts),'-o','HostKeyAlias='+aliases[i],'-o','ConnectTimeout=20','rebecca@'+ip,'python3 -c '+shlex.quote(script.replace('PIDS',repr([[16788],[17791]][i])))]
 try:
  r=subprocess.run(command,capture_output=True,text=True,timeout=45)
  return {'worker':i,'result':json.loads(r.stdout) if r.returncode==0 else {'error':'SSH exit '+str(r.returncode)}}
 except subprocess.TimeoutExpired:return {'worker':i,'error':'45-second SSH timeout'}
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(read,range(2)))
record={'identity':identity,'captured_at':time.time(),'workers':results,'verified_idle':False,'note':'Exact previous PIDs only; absence does not establish idleness or ownership'}
(root/'v5p16-owner-detail.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2))
