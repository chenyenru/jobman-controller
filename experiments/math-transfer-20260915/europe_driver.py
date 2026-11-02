"""Validate the portable SFT checkpoint, then move production to the second TPU."""
import json,time,subprocess,shlex,fcntl,os
from pathlib import Path
from parallel_monitor import rpc,observe
from monitor import atomic,Database,yaml
R=Path(__file__).parent;E=R/'europe-sft';REMOTE='/home/rebecca/math-transfer-20260915';receipt=json.loads((E/'.claim.json').read_text())
def command(cmd):
 i=receipt['identity'];p=subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',i['tpu_name'],'--zone='+i['zone'],'--project=vision-mix','--worker=0','--command='+cmd],capture_output=True,text=True,timeout=180)
 if p.returncode:raise RuntimeError(p.stderr[-2200:])
 return p.stdout
def state(phase,**kw):atomic(E/'driver-status.json',dict(phase=phase,observed_at=time.time(),**kw))
def launch(mode):
 name='math-transfer-europe-sft-'+mode+'-20260915';command('systemd-run --user --unit='+name+' --collect --property=LimitNOFILE=65536 --property=WorkingDirectory='+REMOTE+' /usr/bin/python3 '+REMOTE+'/wrapper.py sft '+mode);state('PROCESS_SUBMITTED',mode=mode,unit=name)
try:
 while True:
  x=rpc(receipt,"import pathlib,json;r=pathlib.Path("+repr(REMOTE)+");print(json.dumps({n:json.loads((r/n).read_text()) for n in ['checkpoint-ready.json','runtime-ready.json','bootstrap_download-status.json','setup_runtime-status.json'] if (r/n).exists()}))")
  if any(y.get('phase')=='SETUP_FAILED' for y in x.values()):raise RuntimeError('Setup failure: '+json.dumps(x))
  if 'checkpoint-ready.json' in x and 'runtime-ready.json' in x:break
  state('STAGING',evidence=x);time.sleep(60)
 output=command('cd '+REMOTE+' && /home/rebecca/qwen35-gsm8k-eval-20260911/.venv/bin/python eval_qwen.py --variant sft --prepare');protocol=json.loads(output)
 old=json.loads((R/'qwen-sft/protocol.json').read_text());allowed={'checkpoint','checkpoint_hf_source','resolved_cli_overrides','evaluator_sha256','protocol_hash'}
 assert all(protocol[k]==v for k,v in old.items() if k not in allowed),'Unexpected semantic/runtime protocol difference'
 a=[x for x in old['resolved_cli_overrides'] if not x.startswith('load_parameters_path=')];b=[x for x in protocol['resolved_cli_overrides'] if not x.startswith('load_parameters_path=')];assert a==b
 (E/'qwen-sft').mkdir(exist_ok=True);atomic(E/'qwen-sft/protocol.json',protocol);state('PROTOCOL_VERIFIED',protocol_hash=protocol['protocol_hash'])
 launch('smoke')
 while True:
  x=observe(receipt,'sft');state('SMOKE_CHECKING',evidence=x)
  if x.get('wrapper',{}).get('phase')=='FAILED':raise RuntimeError('Europe smoke failed')
  if x.get('wrapper',{}).get('phase')=='SMOKE_GENERATED' and x['wrapper'].get('exit_code')==0:break
  time.sleep(60)
 rows=rpc(receipt,"import pathlib,json;p=pathlib.Path("+repr(REMOTE+'/qwen-sft/batch-0000.jsonl')+");print(json.dumps([json.loads(l) for l in p.read_text().splitlines()]))")
 previous=json.loads((R/'qwen-sft/smoke-review-evidence.json').read_text())['rows'];assert len(rows)==len(previous)==8
 for a,b in zip(rows,previous):
  for k in ['index','question','reference','prompt','prompt_length','completion_token_ids','generated_text','stop_token_id','finish_reason','correct','predicted_number','target_number']:assert a[k]==b[k],('Portable checkpoint smoke differs',a['index'],k)
  assert a['protocol_hash']==protocol['protocol_hash']
 review={'approved_for_full':True,'protocol_hash':protocol['protocol_hash'],'examples':8,'reviewed_at':time.time(),'review_type':'Every prompt, generated token, decoded answer, stop marker and independently validated score matches the original east5 SFT smoke; native checkpoint SHA256 verified before restore.'}
 atomic(E/'qwen-sft/smoke-reviewed.json',review);atomic(E/'qwen-sft/smoke-review-evidence.json',{'rows':rows,'protocol':protocol})
 command('python3 -c '+shlex.quote('import pathlib;pathlib.Path('+repr(REMOTE+'/qwen-sft/smoke-reviewed.json')+').write_text('+repr(json.dumps(review))+')'))
 # Stop only the controller waiting to submit SFT on east5; leave base inference running.
 c=json.loads((R/'continuation-status.json').read_text());assert not (c.get('variant')=='sft' and c.get('mode')=='full'),'East5 already submitted SFT full; refuse duplicate'
 subprocess.run(['systemctl','--user','stop','math-transfer-smoke-gate-r2-20260915.service'],check=True)
 east=json.loads((R/'.claim.json').read_text());x=rpc(east,"import pathlib,json;print(pathlib.Path("+repr(REMOTE+'/wrapper-status.json')+").read_text())");assert x['variant']=='base' and x['mode']=='full','East5 moved beyond base; refuse duplicate'
 subprocess.run(['systemctl','--user','stop','math-transfer-qwen-monitor-r3-20260915.service'],check=True)
 atomic(R/'qwen-sft/east5-smoke-protocol.json',old);atomic(R/'qwen-sft/protocol.json',protocol)
 db=Database()
 with (db.root/'external-inference-controller.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);p=db.root/'control-board.yaml';board=yaml.safe_load(p.read_text())
  for e in board['experiments']:
   if e['id']==east['experiment_id']:e['title']='Qwen3.5 Base · MATH500 transfer (SFT runs in parallel on Europe)'
  t=p.with_suffix('.tmp-parallel-title');t.write_text(yaml.safe_dump(board,sort_keys=False));os.replace(t,p)
  db.set_experiment_lifecycle(east['experiment_id'],'ACTIVE',note='Scope is base full evaluation; SFT production transferred to qwen35-sft934-math500-transfer-europe-20260915 after exact smoke-output equivalence. Original SFT smoke retained.')
 launch('full')
 subprocess.run(['systemd-run','--user','--unit=math-transfer-parallel-monitor-20260915','--collect','--property=WorkingDirectory='+str(R),str(R/'tools-venv/bin/python'),str(R/'parallel_monitor.py')],check=True)
 state('PRODUCTION_SUBMITTED_PARALLEL_WITH_BASE',protocol_hash=protocol['protocol_hash'])
except Exception as e:
 state('BLOCKED',error=repr(e));raise
