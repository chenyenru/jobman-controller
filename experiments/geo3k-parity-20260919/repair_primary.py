from control import *
import netrc,hashlib,tarfile,time
from jobman.database import Database
from jobman.external import ExternalRuns
cloud();idle()
claim=json.loads((ROOT/'claim.json').read_text())
from controller import observe_workers
rows=observe_workers(claim)
assert all(r.get('identity_matches') and r['state']=='FAILED' and not r['child_exists'] and not r['wrapper_exists'] for r in rows)
ExternalRuns(Database()).observe(claim['claim_token'],'ABSENT',detail='All eight wrappers and children exited after W&B primary rank mismatch; all 32 chips verified idle. Applying targeted physical/JAX rank fix.')
# Preserve the old manifest before updating deployment details; no inference occurred.
old=ROOT/'protocol.json';digest=hashlib.sha256(old.read_bytes()).hexdigest();(ROOT/('protocol-'+digest+'.json')).write_bytes(old.read_bytes())
p=ROOT/'launch_worker.sh';s=p.read_text().replace('if [[ "$worker" == 0 ]]','if [[ "$worker" == 2 ]]');p.write_text(s)
p=ROOT/'entry.py';s=p.read_text().replace("step=kwargs['step'];primary=jax.process_index()==0", "step=kwargs['step'];primary=int(os.environ['JAX_PROCESS_ID'])==0");p.write_text(s)
p=json.loads(old.read_text());p['placement']={'physical_to_jax_rank':[1,3,0,2,7,4,6,5],'wandb_physical_worker':2,'checkpoint_archive_physical_worker':0}
p['deployment_fixes']=['First attempt failed before inference: JAX primary is physical worker 2. W&B auth now scoped to worker 2; archive publication stays on local NFS server worker 0.']
p['file_sha256']={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in p['file_sha256']}
old.write_text(json.dumps(p,indent=2,sort_keys=True)+'\n');(ROOT/'protocol.sha256').write_text(hashlib.sha256(old.read_bytes()).hexdigest()+'\n')
with tarfile.open(ROOT/'primary-fix.tar.gz','w:gz') as tar:
 for f in ['entry.py','launch_worker.sh','protocol.json','protocol.sha256']:tar.add(ROOT/f,arcname=f)
def copy(i):
 subprocess.run(['scp','-q','-i',KEY,str(ROOT/'primary-fix.tar.gz'),'rebecca@'+hosts()[i]+':'+str(ROOT)+'/primary-fix.tar.gz'],check=True,timeout=45)
 r=ssh(i,f'cd {ROOT} && tar -xzf primary-fix.tar.gz --no-same-owner --no-same-permissions');r.check_returncode()
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(copy,range(8)))
auth=netrc.netrc().authenticators('api.wandb.ai');assert auth and auth[2]
r=subprocess.run(['ssh','-o','BatchMode=yes','-i',KEY,'rebecca@'+hosts()[2],f'umask 077; mkdir -p {ROOT}/.auth; cat >{ROOT}/.auth/wandb'],input=auth[2],text=True,capture_output=True,timeout=30);r.check_returncode()
Database().record_workload_heartbeat(EXPERIMENT,job_id=None,phase='recovering-primary-rank-fix',completed_units=None,total_units=80,detail=json.dumps({'diagnosis':p['deployment_fixes'][0],'failed_attempts_without_progress':1,'manifest_sha256':(ROOT/'protocol.sha256').read_text().strip()}))
print('Targeted primary-rank fix deployed; first absence fence recorded')
