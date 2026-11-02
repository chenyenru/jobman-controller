"""Bounded direct worker evidence through existing exact-node SSH trust only."""
import json,sys,time,subprocess,shlex,ipaddress
from pathlib import Path
from jobman.database import Database
from jobman.board_probe import _known_host_aliases,_worker_source,_topology
sys.path.insert(0,'/home/rebecca/controller/four-experiments-20260905')
from board_cloud_reader import ExactTpuReader
rid=sys.argv[1];db=Database();identity=db.resource_observation_identity(rid)
reader=ExactTpuReader();node=reader.describe(identity);count=len(node['networkEndpoints'])
if node['state']!='READY':raise ValueError('Node not READY')
hosts=Path('/home/rebecca/.ssh/google_compute_known_hosts');aliases=_known_host_aliases(node,count,hosts)
family,devices=_topology(identity['accelerator'],count)
result={'resource_id':rid,'identity':identity,'cloud_node_id':node['id'],'checked_at':time.time(),'workers':[],'verified_idle':False}
for index,endpoint in enumerate(node['networkEndpoints']):
 address=endpoint.get('accessConfig',{}).get('externalIp') or endpoint['ipAddress'];ipaddress.ip_address(address)
 request={'index':index,'family':family,'devices_expected':devices,'capacity_script_sha256':[]}
 source=_worker_source()
 if "--deepscaler-platform" in sys.argv or "--gemma-platform" in sys.argv:
  expected=("8158810171754050843","europe-west4-a-v6e8-extra2-20260913:1") if "--gemma-platform" in sys.argv else ("8093277981547329682","europe-west4-v6e8-extra-20260914:0")
  if (str(node["id"]),rid)!=expected:raise ValueError("Unapproved platform identity")
  sys.path.insert(0,"/home/rebecca/ngu-section5-20260916/sync-grpo")
  from replacement_ownership import source as platform_source
  source=platform_source()
  if "--gemma-platform" in sys.argv:
   source=source.replace("'/usr/lib/snapd/snapd':'snapd.service'", "'/snap/snapd/27738/usr/lib/snapd/snapd':'snapd.service'")
 if '--central-platform' in sys.argv:
  if (str(node['id']),rid)!=('384943790597122421','us-central1-b-v6e32-two-20260914:1'):raise ValueError('Unreviewed central platform identity')
  from central_platform import source as central_source
  source=central_source()
 if '--provenance' in sys.argv:
  source="""import json,subprocess,time
p=subprocess.run(['sudo','-n','docker','ps','-q'],capture_output=True,text=True,timeout=15,check=True)
ids=p.stdout.split()
if len(ids)>32:raise ValueError('Container bound exceeded')
rows=[]
for cid in ids:
 p=subprocess.run(['sudo','-n','docker','inspect','--format','{{json .Name}} {{json .Config.Image}} {{json .Image}} {{json .State.Pid}} {{json .State.Status}}',cid],capture_output=True,text=True,timeout=5,check=True)
 rows.append({'id':cid,'provenance':p.stdout.strip()})
print(json.dumps({'observed_at':time.time(),'containers':rows}))
"""
 if '--process-details' in sys.argv:
  source="""import json,pathlib,os,time
rows=[]
for pid in SELECTED_PIDS:
 p=pathlib.Path('/proc')/str(pid)
 try:
  args=(p/'cmdline').read_bytes().split(b'\\0')
  paths=[a.decode(errors='replace') for a in args if a.startswith(b'/') and len(a)<400 and b'=' not in a]
  rows.append({'pid':pid,'exe':os.readlink(p/'exe'),'cwd':os.readlink(p/'cwd'),'path_arguments':paths,'cgroup':(p/'cgroup').read_text(),'start_ticks':(p/'stat').read_text().rsplit(')',1)[1].split()[19]})
 except OSError as e:rows.append({'pid':pid,'error':type(e).__name__})
print(json.dumps({'observed_at':time.time(),'process_details':rows}))
"""
 if '--process-details' in sys.argv:
  previous=json.loads((Path('/home/rebecca/tpu-utilization-20260917')/('direct-worker-'+rid.replace(':','-')+'.json')).read_text())
  if previous['cloud_node_id']!=node['id'] or previous['identity']!=identity:raise ValueError('Process evidence belongs to another physical node')
  selected=[x['pid'] for x in previous['workers'][index]['processes'] if x.get('executable') in ('/usr/bin/python3.10','/usr/bin/dash','/bin/dash','/bin/bash','/opt/collectd/sbin/collectd')]
  source=source.replace('SELECTED_PIDS',repr(selected))
 command=['ssh' ,'-i','/home/rebecca/.ssh/google_compute_engine','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','UpdateHostKeys=no','-o','IdentitiesOnly=yes','-o','UserKnownHostsFile='+str(hosts),'-o','HostKeyAlias='+aliases[index],'-o','ConnectTimeout=20','rebecca@'+address,'sudo -n python3 -c '+shlex.quote(source)+' '+shlex.quote(json.dumps(request))]
 try:
  p=subprocess.run(command,capture_output=True,text=True,timeout=60)
  if p.returncode:raise ValueError('SSH exit '+str(p.returncode)+': '+p.stderr[-500:])
  if len(p.stdout)>262144:raise ValueError('Worker evidence exceeds bound')
  result['workers'].append(json.loads(p.stdout))
 except (ValueError,subprocess.TimeoutExpired) as e:result['workers'].append({'index':index,'error':str(e)})
current=reader.describe(identity)
result['physical_identity_rechecked']=all(current.get(k)==node.get(k) for k in ('id','createTime','networkEndpoints')) and db.resource_observation_identity(rid)==identity
result['completed_at']=time.time()
result['verified_idle']=result['physical_identity_rechecked'] and len(result['workers'])==count and all(w.get('device_idle') is True and not w.get('error') for w in result['workers'])
path=Path('/home/rebecca/tpu-utilization-20260917')/(('gemma-platform-ownership-' if '--gemma-platform' in sys.argv else 'deepscaler-ownership-' if '--deepscaler-platform' in sys.argv else 'process-details-' if '--process-details' in sys.argv else 'container-provenance-' if '--provenance' in sys.argv else 'direct-worker-')+rid.replace(':','-')+'.json');path.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
