"""Bounded exact-node read-only container provenance; never idleness or launch authority."""
import json,sys,time,subprocess,shlex,ipaddress
from pathlib import Path
from jobman.database import Database
from jobman.board_probe import _known_host_aliases
sys.path.insert(0,'/home/rebecca/controller/four-experiments-20260905')
from board_cloud_reader import ExactTpuReader
ROOT=Path('/home/rebecca/tpu-utilization-20260917')
identity=json.loads((ROOT/'deepscaler-replacement-trust/identity.json').read_text())
record=json.loads((ROOT/'deepscaler-replacement-trust/applied.json').read_text())
rid='europe-west4-v6e8-extra-20260914:0'
result={'observed_at':time.time(),'resource_id':rid,'identity':identity,'read_only':True,'verified_idle':False}
try:
 if Database().resource_observation_identity(rid)!=identity:raise ValueError('Replacement identity changed')
 node=ExactTpuReader().describe(identity)
 if node['id']!=record['cloud_node_id'] or node['createTime']!=record['createTime'] or node['state']!='READY' or len(node['networkEndpoints'])!=1:raise ValueError('Physical identity/readiness changed')
 hosts=Path('/home/rebecca/.ssh/google_compute_known_hosts');alias=_known_host_aliases(node,1,hosts)[0]
 address=node['networkEndpoints'][0]['accessConfig']['externalIp'];ipaddress.ip_address(address)
 script="""import json,subprocess
ids=subprocess.run(['sudo','-n','docker','ps','-aq'],capture_output=True,text=True,timeout=15)
if ids.returncode or ids.stderr.strip():raise RuntimeError('Container enumeration failed')
values=ids.stdout.split()
if len(values)>32 or any(not x.isalnum() for x in values):raise RuntimeError('Unexpected container identifiers')
rows=[]
for value in values:
 fmt='{{json .Name}} {{json .Config.Image}} {{json .Image}} {{json .State.Pid}} {{json .State.Status}}'
 p=subprocess.run(['sudo','-n','docker','inspect','--format',fmt,value],capture_output=True,text=True,timeout=5)
 if p.returncode or p.stderr.strip():raise RuntimeError('Container provenance inaccessible')
 rows.append({'container_id':value,'identity':p.stdout.strip()})
print(json.dumps({'containers':rows,'scope':'Container image/name/state only; no environment or credentials'}))
"""
 command=['ssh','-i','/home/rebecca/.ssh/google_compute_engine','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','UpdateHostKeys=no','-o','IdentitiesOnly=yes','-o','UserKnownHostsFile='+str(hosts),'-o','HostKeyAlias='+alias,'-o','ConnectTimeout=20','rebecca@'+address,'python3 -c '+shlex.quote(script)]
 p=subprocess.run(command,capture_output=True,text=True,timeout=60)
 if p.returncode:raise RuntimeError(p.stderr[-1000:])
 if len(p.stdout)>65536:raise ValueError('Provenance output exceeds bound')
 result.update(json.loads(p.stdout));result['cloud_node_id']=node['id']
except Exception as e:result['error']=str(e)
result['completed_at']=time.time();(ROOT/'deepscaler-platform-provenance.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
