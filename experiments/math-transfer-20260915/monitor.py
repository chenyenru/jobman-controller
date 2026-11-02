"""Finish authorized evaluations: capture evidence, validate archives, release claims."""
import fcntl,hashlib,json,os,shlex,subprocess,sys,tarfile,time,re
from decimal import Decimal
from pathlib import Path
sys.path.insert(0,'/home/rebecca/repo/jobman')
import yaml
from jobman.database import Database
from jobman.external import ExternalRuns
from jobman.board_assignments import request_lock
from inspect_runs import inspect
ROOT=Path(__file__).parent
SPECS={'qwen':{'receipt':'.claim.json','root':'/home/rebecca/math-transfer-20260915','variants':['qwen-base','qwen-sft'],'archive':'completed-evaluation.tar'},'e4b':{'receipt':'.e4b-claim.json','root':'/home/rebecca/gsm8k-e4b-zero-shot-matched-20260915','variants':['e4b-base'],'archive':'results/completed-evaluation-0000-500.tar'}}
def atomic(p,x):
 t=p.with_name(p.name+'.tmp-monitor');t.write_text(json.dumps(x,sort_keys=True,indent=2)+'\n');os.replace(t,p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ssh(tpu,code):
 r=subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',tpu,'--zone=us-east5-b','--project=vision-mix','--worker=0','--command=python3 -c '+shlex.quote(code)],capture_output=True,text=True,timeout=150)
 if r.returncode:raise RuntimeError(r.stderr[-1200:])
 return json.loads(r.stdout.strip().splitlines()[-1])
from eval_qwen import number,equivalent

def audit(archive,expected,variant):
 with tarfile.open(archive) as tar:
  protocol=json.load(tar.extractfile('protocol.json'));summary=json.load(tar.extractfile('summary.json'))
  rows=[json.loads(l) for l in tar.extractfile('generations.jsonl')]
 assert [r['index'] for r in rows]==list(range(500))
 dataset=json.loads((ROOT/'test.json').read_text())
 assert all(r['question']==d['question'] and r['reference']==d['answer'] for r,d in zip(rows,dataset))
 assert protocol['num_fewshot']==0 and protocol['max_new_tokens']==2048
 assert all(r['protocol_hash']==protocol['protocol_hash'] for r in rows)
 p=dict(protocol);digest=p.pop('protocol_hash');assert hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':')).encode()).hexdigest()==digest
 for r in rows:
  pred=number(r['generated_text']); target=number(r['reference'])
  assert bool(target) and equivalent(pred,target)==r['correct']
  assert (None if not pred else str(pred))==r['predicted_number']
  assert len(r['completion_token_ids'])<=2048
 correct=sum(r['correct'] for r in rows);assert correct==summary['correct']==expected['correct']
 result={'variant':variant,'correct':correct,'total':500,'accuracy':correct/500,'truncated':sum(r['finish_reason']=='length' for r in rows),'extraction_failures':sum(r['predicted_number'] is None for r in rows),'protocol_hash':digest,'archive_sha256':sha(archive),'archive_path':str(archive),'verified_at':time.time()}
 local=archive.parent
 with tarfile.open(archive) as tar:
  for name in ['protocol.json','summary.json','generations.jsonl']:
   target=local/name; data=tar.extractfile(name).read()
   if target.exists():assert target.read_bytes()==data or name=='protocol.json'
   target.write_bytes(data)
 atomic(local/'verified-summary.json',result)
 return result

def finalize(which,receipt,results):
 db=Database();store=ExternalRuns(db);rid=receipt['resource_id'];exp=receipt['experiment_id']
 with (db.root/'external-inference-controller.lock').open('a') as held:
  fcntl.flock(held,fcntl.LOCK_EX)
  runs=store.rows(exp);run=next(r for r in runs if r['run_id']==receipt['run_id'])
  if run['state']=='SUCCEEDED':return
  assert db.resource_observation_identity(rid)==receipt['identity'], 'Resource identity changed; preserve claim for review'
  spec=SPECS[which]
  code="""import pathlib,json,subprocess
root=pathlib.Path(ROOT_VALUE)
s=json.loads((root/'wrapper-status.json').read_text());assert s['run_id']==RUN_VALUE and s['phase']=='COMPLETE' and s['exit_code']==0 and s['child_pid'] is None
r=subprocess.run(['sudo','-n','fuser',*[f'/dev/vfio/{i}' for i in range(8)]],capture_output=True,text=True)
assert r.returncode==1 and not r.stdout.strip() and not r.stderr.strip()
print(json.dumps({'idle':True}))""".replace('ROOT_VALUE',repr(spec['root'])).replace('RUN_VALUE',repr(receipt['run_id']))
  assert ssh(receipt['identity']['tpu_name'],code)['idle']
  index=ROOT/(which+'-verified-results.json');atomic(index,results)
  store.observe(receipt['claim_token'],'SUCCEEDED',detail=json.dumps({'phase':'COMPLETE','results':results,'all_devices_idle':True}),output_uri=index.as_uri(),output_checksum='sha256:'+sha(index))
  db.set_experiment_lifecycle(exp,'COMPLETED',note='All requested zero-shot outputs verified, controller archives retained, scores recomputed, devices idle.')
  boardpath=db.root/'control-board.yaml';board=yaml.safe_load(boardpath.read_text())
  for e in board['experiments']:
   if e['id']==exp:e['assigned_resource_ids']=[r for r in e.get('assigned_resource_ids',[]) if r!=rid]
  tmp=boardpath.with_name(boardpath.name+'.tmp-matched-final');tmp.write_text(yaml.safe_dump(board,sort_keys=False));os.replace(tmp,boardpath)
  with request_lock(db.root):
   p=db.root/'board-resource-assignments.json';mapping=json.loads(p.read_text())
   if mapping.get(rid,{}).get('experiment_id')==exp:del mapping[rid];atomic(p,mapping)
  db.update_resource(rid,'IDLE')

def main(which):
 spec=SPECS[which];receipt=json.loads((ROOT/spec['receipt']).read_text());tpu=receipt['identity']['tpu_name']
 lock=(ROOT/(which+'-monitor.lock')).open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 import wandb
 wb=None;last_seen=None;results=[]
 while True:
  try:
   inspect(which)
   folders={v:spec['root']+('/'+v if which=='qwen' else '') for v in spec['variants']}
   code="""import json,pathlib
folders=FOLDERS_VALUE
out={}
for name,path in folders.items():
 root=pathlib.Path(path); entry={}
 for key,relative in [('complete','completed.json'),('progress','progress.json'),('protocol',PROTOCOL_VALUE)]:
  p=root/relative
  if p.exists():entry[key]=json.loads(p.read_text())
 out[name]=entry
print(json.dumps(out))""".replace('FOLDERS_VALUE',repr(folders)).replace('PROTOCOL_VALUE',repr('protocol.json' if which=='qwen' else 'results/protocol.json'))
   report=ssh(tpu,code)
   if which=='e4b' and report['e4b-base'].get('protocol') and wb is None:
    wb=wandb.init(entity='yec01764',project='gsm8k-zero-shot-matched',id='gemma4-e4b-base-chat1024-20260915',name='Gemma 4 E4B base GSM8K 0-shot 1024-new',resume='allow',config=report['e4b-base']['protocol'])
    atomic(ROOT/'e4b-wandb.json',{'url':wb.url,'id':wb.id})
   if wb:
    progress=report['e4b-base'].get('progress',{})
    if progress.get('observed_at')!=last_seen:
     wb.log({k:v for k,v in progress.items() if isinstance(v,(int,float,str,bool))});last_seen=progress.get('observed_at')
   atomic(ROOT/(which+'-monitor-status.json'),{'phase':'MONITORING','observed_at':time.time(),'variants':{v:{k:x[k] for k in ['complete','progress'] if k in x} for v,x in report.items()}})
   if all(x.get('complete',{}).get('completed')==500 for x in report.values()):
    results=[]
    for variant,entry in report.items():
     remote=folders[variant]+'/'+spec['archive']; local=ROOT/variant;local.mkdir(exist_ok=True); archive=local/'completed-evaluation.tar'
     if not archive.exists():
      tmp=archive.with_suffix('.download')
      subprocess.run(['gcloud','compute','tpus','tpu-vm','scp',tpu+':'+remote,str(tmp),'--zone=us-east5-b','--project=vision-mix','--worker=0'],check=True,timeout=240,capture_output=True,text=True);os.replace(tmp,archive)
     assert sha(archive)==entry['complete']['archive_sha256']
     results.append(audit(archive,entry['complete'],variant))
    from compare import compare
    compare()
    finalize(which,receipt,results)
    if wb:wb.summary.update(results[0]);wb.finish()
    atomic(ROOT/(which+'-monitor-status.json'),{'phase':'COMPLETE','results':results,'observed_at':time.time()});return
   inspection=json.loads((ROOT/(which+'-inspection.json')).read_text())
   if inspection['status'].get('exit_code') not in [None,0]:
    if wb:wb.finish(exit_code=1)
    atomic(ROOT/(which+'-monitor-status.json'),{'phase':'FAILED','wrapper':inspection['status'],'observed_at':time.time()});return
  except Exception as exc:
   atomic(ROOT/(which+'-monitor-status.json'),{'phase':'OBSERVATION_OR_FINALIZATION_ERROR','error':repr(exc),'observed_at':time.time()})
   print(repr(exc),flush=True)
  time.sleep(60)
if __name__=='__main__':main(sys.argv[1])
