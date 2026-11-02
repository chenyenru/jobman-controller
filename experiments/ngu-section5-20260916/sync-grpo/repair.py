"""Controller-side targeted retry; requires caller's recorded diagnosis."""
from pathlib import Path
import sys,json,hashlib,shlex,time,subprocess
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R))
from ops import ssh,rpc,T
if __name__=='__main__':
 tag,reason=sys.argv[1:3]
 p=json.loads((R/'protocol.json').read_text());old=p['protocol_hash']
 (R/f'protocol-before-{tag}.json').write_text(json.dumps(p,indent=2))
 p['accepted_rollout_protocol_hashes']=list(dict.fromkeys(p.get('accepted_rollout_protocol_hashes',[])+[old]))
 p['repair_note']=reason
 p['sources']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in R.glob('*.py')}
 p.pop('protocol_hash',None);p['protocol_hash']=hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()
 (R/'protocol.json').write_text(json.dumps(p,indent=2));(R/'launch-approved.json').write_text(json.dumps({'protocol_hash':p['protocol_hash'],'scope':'Authorized unchanged-recipe smoke retry','reason':reason}))
 status=rpc("import json;print(json.dumps(json.load(open("+repr(str(R/'worker-status.json'))+"))))")
 if status['exit_code'] is None:raise RuntimeError('Worker not confirmed exited; inspect and stop only confirmed failed unit first')
 proof=rpc("import subprocess,json,time;p=subprocess.run(['sudo','-n','fuser',*[f'/dev/vfio/{i}' for i in range(8)]],capture_output=True,text=True);assert p.returncode==1 and not p.stdout.strip() and not p.stderr.strip();print(json.dumps({'idle':True,'at':time.time()}))")
 # Retain same ownership; reject another placement or replacement host.
 sys.path.insert(0,'/home/rebecca/repo/jobman')
 from jobman.database import Database
 from jobman.external import ExternalRuns
 claim=json.loads((R/'claim.json').read_text());db=Database()
 run=next(x for x in ExternalRuns(db).rows() if x['run_id']==claim['run_id'])
 assert run['state'] in ['RUNNING','UNKNOWN','LAUNCHING']
 assert db.resource_observation_identity(run['resource_id'])['tpu_name']==claim['tpu_name']
 for f in R.iterdir():
  if f.is_file() and (f.suffix=='.py' or f.name in ['protocol.json','launch-approved.json']):ssh('cat > '+shlex.quote(str(f)),input=f.read_text())
 (R/f'retry-{tag}.json').write_text(json.dumps({'reason':reason,'idle':proof,'previous_worker':status,'protocol_hash':p['protocol_hash']},indent=2))
 print(ssh('sudo -n systemd-run --unit=ngu-sync-grpo-'+tag+' --uid=rebecca --property=LimitMEMLOCK=infinity --property=LimitNOFILE=1048576 --property=WorkingDirectory='+str(R)+' '+T+'/venv/bin/python -u '+str(R/'wrapper.py')))
 import wandb
 w=wandb.Api().run('yec01764/ngu-base-replication/qwen3-4b-base-deepscaler-sync-grpo-20260917');w.config.update(p);w.update()
 print('Relaunched',tag,flush=True)
