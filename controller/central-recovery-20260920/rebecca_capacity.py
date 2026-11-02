"""Discover every rebecca-named v6e-32 in allowed zones; never provision or preempt."""
import concurrent.futures,fcntl,hashlib,json,shlex,subprocess,time
from pathlib import Path
import google.auth,yaml
from google.auth.transport.requests import AuthorizedSession
ROOT=Path(__file__).parent
BUCKETS={'us-east5-b':'rebecca_east5','europe-west4-a':'rebecca_europe_west4','us-central1-b':'rebecca_central1'}
def matches(node):return 'rebecca' in node['name'].split('/')[-1].lower() and node.get('acceleratorType')=='v6e-32'
def usable(row):return row['node'].get('state')=='READY' and row['node'].get('health')=='HEALTHY' and len(row['workers'])==8 and all(w.get('idle') is True for w in row['workers'])
def write(path,value):
 t=path.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2));t.replace(path)
JOURNAL=Path('/home/rebecca/queue-recovery-20260914/recover-all-ongoing-journal.json')
def inflight_replacements(path=None):
 """Names the queue-recovery loop currently owns: each in-flight replacement candidate and the
 original it is releasing. Its failed-candidate cleanup refuses to delete a name registered under
 any other resource, so registering one of these deadlocks that slot's recovery until a human
 clears the row. A completed handoff moves the pair into replacement_history and clears
 'replacement', so this view only ever covers genuinely in-flight names."""
 try:journal=json.loads((path or JOURNAL).read_text())
 except (FileNotFoundError,ValueError):return {}
 return {x[k]:rid for rid,entry in journal.items() for x in [(entry or {}).get('replacement') or {}] for k in ('new','old') if x.get(k)}
def register_nodes(rows,reservations=None,inflight=None):
 from jobman.database import Database
 from jobman.config import QueueConfig
 db=Database()
 with db.connect() as c:known={r['tpu_name']:r['id'] for r in c.execute('SELECT id,tpu_name FROM resources').fetchall()}
 reserved=None
 for row in rows:
  node=row['node'];name=node['name'].split('/')[-1];zone=node['name'].split('/')[3]
  if zone not in BUCKETS:
   if name in known:row['resource_id']=known[name]
   continue
  if name not in known and node.get('labels',{}).get('jobman-recovery'):
   if reserved is None:
    if reservations is None:
     from staging_reservations import reservations as live_reservations
     reservations=live_reservations
    reserved=dict(reservations());reserved.update(inflight_replacements() if inflight is None else inflight())
   if name in reserved:
    row.pop('resource_id',None);row['registration_deferred']='Capacity controller owns replacement handoff';continue
   # jobman-recovery label is a creation-time tag that never gets cleared, so its presence alone is
   # not ownership: a node absent from both views below is one nothing is staging on and no recovery
   # slot is holding, and it registers like any other discovered node (2026-09-24: deferring on the
   # label alone was starving DeepScaleR, which can only see resource_id-bearing nodes, of every
   # v6e-32 stopturn's controller had ever touched -- including ones abandoned to preemption).
   # Both views are needed. reservations() covers workload controllers actively staging; it cannot
   # see the queue-recovery loop's own in-flight replacement candidates, and registering one of
   # those deadlocked all six east5-b v6e-32 slots for 11h on 2026-09-24 -- see
   # inflight_replacements() for the mechanism.
  if name not in known:
   q=yaml.safe_load(Path('/home/rebecca/geo3k-parity-20260919/existing-capacity.queue.yaml').read_text());qid='rebecca-discovered-'+hashlib.sha256(node['name'].encode()).hexdigest()[:12]
   q.update(name=qid,capacity=1,resource_name_prefix=qid);q['tpu']['zone']=zone;q['storage']['bucket']=BUCKETS[zone]
   cfg=QueueConfig.model_validate(q);payload=cfg.model_dump_json();path=ROOT/(qid+'.yaml');path.write_text(yaml.safe_dump(q,sort_keys=False))
   db.register_queue(name=qid,config_path=str(path),config_json=payload,config_hash=hashlib.sha256(payload.encode()).hexdigest());db.mark_queue(qid,'STOPPED');db.ensure_resources(qid,1,user='rebecca',resource_name_prefix=qid)
   rid=qid+':0';db.replace_absent_resource_identity(rid,name);known[name]=rid
  row['resource_id']=known[name]
 return rows
def scan(max_age=60,register=False):
 with (ROOT/'rebecca-capacity.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  path=ROOT/'rebecca-capacity.json'
  if path.exists():
   old=json.loads(path.read_text())
   if time.time()-old['at']<=max_age:
    if register:old['nodes']=register_nodes(old['nodes']);write(path,old)
    return old
  creds=google.auth.default(scopes=['https://www.googleapis.com/auth/cloud-platform'])[0]
  def listing(zone):
   session=AuthorizedSession(creds);nodes=[];token=None
   while True:
    r=session.get('https://tpu.googleapis.com/v2/projects/vision-mix/locations/'+zone+'/nodes',params={'pageToken':token} if token else {},timeout=45);r.raise_for_status();v=r.json();nodes.extend(n for n in v.get('nodes',[]) if matches(n));token=v.get('nextPageToken')
    if not token:break
   queued=[];token=None
   while True:
    r=session.get('https://tpu.googleapis.com/v2alpha1/projects/vision-mix/locations/'+zone+'/queuedResources',params={'pageToken':token} if token else {},timeout=45);r.raise_for_status();v=r.json();queued.extend(q for q in v.get('queuedResources',[]) if 'rebecca' in q['name'].split('/')[-1].lower() or any('rebecca' in n.get('nodeId','').lower() for n in q.get('tpu',{}).get('nodeSpec',[])));token=v.get('nextPageToken')
    if not token:return nodes,queued
  # Launch-eligible zones only. Enumerating all ~122 project locations cost ~245
  # API calls per scan and dominated its latency, stretching the verification
  # cadence to ~150s -- while nothing outside BUCKETS can ever be launched on.
  allnodes=[];allqueued=[];errors={};zones=sorted(BUCKETS)
  with concurrent.futures.ThreadPoolExecutor(8) as pool:
   futures={pool.submit(listing,z):z for z in zones}
   for f,z in futures.items():
    try:
     found,queued=f.result();allnodes.extend(found);allqueued.extend(queued)
    except Exception as e:errors[z]=str(e)[:250]
  rows=[{'node':n,'workers':[]} for n in allnodes]
  code="import pathlib,subprocess,json;d=[str(p) for p in pathlib.Path('/dev/vfio').glob('[0-9]*')];p=subprocess.run(['sudo','-n','fuser',*d],capture_output=True,text=True,timeout=10) if d else None;print(json.dumps({'devices':len(d),'idle':bool(len(d)==4 and p.returncode==1 and not p.stdout.strip() and not p.stderr.strip()),'busy':bool(p and p.returncode==0)}))"
  def probe(job):
   idx,w,e=job;v={'worker':w,'at':time.time()};ip=e.get('accessConfig',{}).get('externalIp')
   if not ip:return idx,dict(v,error='No external IP')
   try:
    from jobman.board_probe import _known_host_aliases
    trust=Path('/home/rebecca/.ssh/google_compute_known_hosts')
    try:
     aliases=_known_host_aliases(rows[idx]['node'],len(rows[idx]['node']['networkEndpoints']),trust)
     options=['-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+str(trust),'-o','HostKeyAlias='+aliases[w]]
    except ValueError:
     options=['-o','StrictHostKeyChecking=yes']
    p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',*options,'-i','/home/rebecca/.ssh/google_compute_engine','rebecca@'+ip,'python3 -c '+shlex.quote(code)],capture_output=True,text=True,timeout=25)
    if p.returncode==0:v.update(json.loads(p.stdout))
    else:
     err=p.stderr[-200:];v['error']=err
     v['error_kind']=('host-key' if 'host key' in err.lower() else
                      'unreachable' if any(x in err for x in ('Connection timed out','Connection refused','No route to host')) else 'other')
   except Exception as e:v['error']=str(e)[:200]
   return idx,v
  def establish_trust(row):
   from jobman.board_probe import _known_host_aliases
   n=row['node'];hosts=len(n.get('networkEndpoints',[]))
   # Gate on state alone, matching the probe loop below. A freshly created node
   # reports READY before any health, and skipping trust for it left every
   # worker failing on host-key verification with no recorded reason.
   if n.get('state')!='READY':row['trust_skipped']='state='+str(n.get('state'));return
   trust=Path('/home/rebecca/.ssh/google_compute_known_hosts')
   try:_known_host_aliases(n,hosts,trust);return
   except ValueError as exc:
    if 'missing' not in str(exc):row['trust_error']=str(exc);return
   # Per worker: one unreachable host must not deny trust to the others.
   def one(w):
    try:
     p=subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',n['name'].split('/')[-1],'--project=vision-mix','--zone='+n['name'].split('/')[3],'--worker='+str(w),'--ssh-key-file=/home/rebecca/.ssh/google_compute_engine','--quiet','--command=true'],capture_output=True,text=True,timeout=90)
     return w,(p.stderr[-200:] if p.returncode else None)
    except Exception as exc:return w,str(exc)[-200:]
   with concurrent.futures.ThreadPoolExecutor(max(1,min(8,hosts))) as pool:
    failed={w:e for w,e in pool.map(one,range(hosts)) if e}
   if failed:row['trust_error']=json.dumps(dict(unreachable_workers=sorted(failed),detail=next(iter(failed.values()))))[:400]
  with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(establish_trust,rows))
  jobs=[(i,w,e) for i,r in enumerate(rows) if r['node'].get('state')=='READY' for w,e in enumerate(r['node'].get('networkEndpoints',[]))]
  with concurrent.futures.ThreadPoolExecutor(32) as pool:
   for i,v in pool.map(probe,jobs):rows[i]['workers'].append(v)
  if register:rows=register_nodes(rows)
  for r in rows:r['verified_idle']=usable(r)
  result={'at':time.time(),'zones':zones,'launch_zones':list(BUCKETS),'scan_scope':'launch-eligible zones only; nodes and queued resources in other locations are not enumerated','name_contains':'rebecca','nodes':rows,'queued_resources':allqueued,'errors':errors};write(path,result);return result
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');a=p.parse_args();s=scan(0,register=a.register)
 print(json.dumps({'at':s['at'],'errors':s['errors'],'nodes':[{'name':r['node']['name'].split('/')[-1],'zone':r['node']['name'].split('/')[3],'state':r['node'].get('state'),'health':r['node'].get('health'),'idle_workers':sum(w.get('idle',False) for w in r['workers']),'busy_workers':sum(w.get('busy',False) for w in r['workers']),'unreachable_workers':sum('error' in w for w in r['workers']),'verified_idle':r['verified_idle']} for r in s['nodes']]},indent=2))
