"""Bounded read-only SSH/device probes; never changes trust or launches work."""
import sys,json,time,subprocess,shlex
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
P=Path(__file__).resolve().parent
sys.path[:0]=['/home/rebecca/controller/four-experiments-20260905','/home/rebecca/grpo-gsm8k-20260912']
from board_cloud_reader import ExactTpuReader
import auto_gemma_v6e32_smoke as t
from jobman.board_probe import _known_host_aliases
from central_platform import source
inv=json.loads((P/'live-tpu-inventory.json').read_text());reader=ExactTpuReader();nodes=[];tasks=[]
for z in inv['zones']:
 for n in z['nodes']:
  if n['type']!='v6e-32':continue
  if len(sys.argv)>1 and n['name'] not in sys.argv[1:]:continue
  ident={'project':'vision-mix','zone':z['zone'],'tpu_name':n['name'],'accelerator':'v6e-32'}
  try:raw=reader.describe(ident)
  except Exception as exc:
   nodes.append({'identity':ident,'node_id':n.get('id'),'state':'LOOKUP_FAILED','error':str(exc),'workers':[]});continue
  item={'identity':ident,'node_id':raw.get('id'),'state':raw.get('state'),'health':raw.get('health'),'workers':[]};nodes.append(item)
  if raw.get('state')!='READY':continue
  try:aliases=_known_host_aliases(raw,8,t.HOSTS)
  except Exception as e:item['trust_error']=str(e);continue
  for w in range(8):tasks.append((item,raw,aliases,w))
def probe(task):
 item,n,a,w=task;options,host=t.ssh_args(n,a,w);options[options.index('ConnectTimeout=30')]='ConnectTimeout=12'
 script='sudo -n python3 -c '+shlex.quote(source())+' '+shlex.quote(json.dumps({'index':w,'family':'vfio','devices_expected':4,'capacity_script_sha256':[]}))
 try:
  r=subprocess.run(['ssh','-T',*options,host,'bash -lc '+shlex.quote(script)],capture_output=True,text=True,timeout=65)
  out={'worker':w,'exit_code':r.returncode,'at':time.time()}
  if r.returncode==0:
   try:out['evidence']=json.loads(r.stdout)
   except Exception:out['error']='Probe did not return JSON'
  else:out['error']=r.stderr[-1800:]
 except subprocess.TimeoutExpired:out={'worker':w,'at':time.time(),'error':'probe timeout'}
 return item,out
with ThreadPoolExecutor(max_workers=16) as pool:
 for item,out in pool.map(probe,tasks):item['workers'].append(out)
for item in nodes:
 if item['state']=='LOOKUP_FAILED':
  item.update(final_state='LOOKUP_FAILED',identity_stable=False,all_workers_verified_idle=False);continue
 raw=reader.describe(item['identity']);item['final_state']=raw.get('state');item['identity_stable']=str(raw.get('id'))==str(item['node_id']);item['all_workers_verified_idle']=item['identity_stable'] and len(item['workers'])==8 and all(w.get('evidence',{}).get('device_idle') is True for w in item['workers'])
result={'at':time.time(),'inventory_at':inv['attempted_at'],'inventory_complete':inv['complete'],'nodes':nodes}
(P/'current-v6e32-access.json').write_text(json.dumps(result,indent=2)+'\n')
for n in nodes:
 print(json.dumps({'name':n['identity']['tpu_name'],'state':n['final_state'],'all_idle':n['all_workers_verified_idle'],'trust_error':n.get('trust_error'),'cloud_error':n.get('error'),'workers':[{'w':w['worker'],'ok':w.get('exit_code')==0,'error':w.get('error','')[-300:]} for w in n['workers']]}),flush=True)
