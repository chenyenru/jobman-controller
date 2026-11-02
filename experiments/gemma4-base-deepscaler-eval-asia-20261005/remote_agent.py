"""Narrow worker control protocol; assignments contain data, never shell code."""
import json,sys,subprocess,pathlib,time,glob
P=pathlib.Path('/home/rebecca/gemma4-base-deepscaler-eval-asia-20261005');RT='/home/rebecca/gemma4-cot6144-eval-runtime'
DATASETS=['aime','amc','math','minerva','olympiad_bench']
def atomic(p,v):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(v));t.replace(p)
def idle(expected):
 d=glob.glob('/dev/vfio/[0-9]*');p=subprocess.run(['sudo','-n','fuser',*d],capture_output=True,text=True)
 return dict(idle=len(d)==expected and p.returncode==1 and not p.stdout and not p.stderr,devices=len(d),pids=p.stdout)
def unit_active(unit):return subprocess.run(['systemctl','is-active','--quiet',unit]).returncode==0
def main(q):
 op=q['op']
 if op=='idle':return idle(q['devices_expected'])
 if op=='convert':
  unit='gemma-asia-convert';log=P/'convert.log'
  if unit_active(unit):return dict(unit=unit,already_active=True)
  subprocess.run(['sudo','-n','systemctl','reset-failed',unit],capture_output=True,text=True)
  cmd=['sudo','-n','systemd-run','--collect','--uid=rebecca','--unit='+unit,'--property=WorkingDirectory='+str(P),'--setenv=TPU_ZONE='+q['zone'],'--property=StandardOutput=append:'+str(log),'--property=StandardError=append:'+str(log),'bash',str(P/'convert.sh')]
  p=subprocess.run(cmd,capture_output=True,text=True,timeout=30);assert p.returncode==0,p.stderr
  return dict(unit=unit,started_at=time.time())
 if op=='convert_status':
  log=P/'convert.log';text=log.read_text()[-4000:] if log.exists() else ''
  return dict(active=unit_active('gemma-asia-convert'),complete='REGIONAL_CONVERSION_COMPLETE' in text,tail=text[-2500:])
 r=P/'workers'/q['session'];assert r.parent==P/'workers' and '/' not in q['session']
 if op=='launch':
  assert idle(q['devices_expected'])['idle'],'Devices not idle'
  r.mkdir(parents=True,exist_ok=False)
  for name in ['tokenizer','chat_template.jinja']:(r/name).symlink_to(P/name)
  for name in [k+'.json' for k in DATASETS]+['source.json']:(r/name).symlink_to(P/'data'/name)
  for name,value in q['files'].items():
   assert '/' not in name;(r/name).write_text(value)
  atomic(r/'task.json',q['task'])
  unit='gemma-deepscaler-'+q['session'];env={'JAX_PLATFORMS':'tpu','TOKENIZERS_PARALLELISM':'false','TPU_NAME':q['tpu'],'TPU_ZONE':q['task']['zone'],'TPU_WORKER_COUNT':str(q['task']['process_count']),'COT_WORKER_INDEX':str(q['worker_index']),'PYTHONUNBUFFERED':'1','WANDB_MODE':'online','WANDB_RESUME':'allow'}
  if q['task'].get('standalone_host'):
   # Each 4-chip host of a multi-host v6e slice runs as an independent single-process TPU (verified 2026-10-05 on two hosts at once):
   # no slice-wide mesh, so the decode batch is not forced up to fsdp*ep of the whole slice.
   env.update(TPU_SKIP_MDS_QUERY='1',TPU_ACCELERATOR_TYPE='v6e-4',TPU_HOST_BOUNDS='1,1,1',TPU_CHIPS_PER_HOST_BOUNDS='2,2,1',TPU_CHIPS_PER_PROCESS_BOUNDS='2,2,1',TPU_PROCESS_BOUNDS='1,1,1',TPU_VISIBLE_CHIPS='0,1,2,3',TPU_WORKER_ID='0',TPU_WORKER_HOSTNAMES='localhost',TPU_PROCESS_ADDRESSES='localhost:8476',TPU_PROCESS_PORT='8476',CLOUD_TPU_TASK_ID='0',TPU_WORKER_COUNT='1')
  cmd=['sudo','-n','systemd-run','--collect','--uid=rebecca','--unit='+unit,'--property=WorkingDirectory='+str(r),'--property=LimitMEMLOCK=infinity','--property=LimitNOFILE=1048576']+['--setenv='+k+'='+v for k,v in env.items()]
  subprocess.run(['sudo','-n','systemctl','reset-failed',unit],capture_output=True,text=True)
  cmd+=['python3','/home/rebecca/gemma4-cot6144-eval-20260919/tracked_entry.py','--log',str(r/'eval.log'),'--status',str(r/'worker.status.json'),'--run-id',q['run_id'],'--job-id',q['experiment'],'--worker',str(q['worker_index']),'--total-steps',str(q['task']['total']),'--wandb-project','gemma4-deepscaler-eval','--wandb-run-name',q['task']['wandb_id'],'--',RT+'/venv/bin/python','-u',str(r/'evaluate.py')]
  p=subprocess.run(cmd,capture_output=True,text=True,timeout=30);assert p.returncode==0,p.stderr
  return dict(unit=unit,root=str(r),started_at=time.time())
 if op=='poll':
  v={n:json.loads((r/n).read_text()) if (r/n).exists() else None for n in ['worker.status.json','progress.json','result-ref.json','assignment.json','wandb.json']}
  # Send the (large) result only while its lease is still assigned, i.e. before the controller acknowledged it.
  if v['assignment.json'] and v['result-ref.json'] and v['result-ref.json'].get('lease')==v['assignment.json'].get('lease') and (r/'result.json').exists():
   v['result.json']=json.loads((r/'result.json').read_text())
  v['active']=unit_active('gemma-deepscaler-'+q['session'])
  if not v['active']:v['tail']=(r/'eval.log').read_text()[-6000:] if (r/'eval.log').exists() else ''
  return v
 if op=='assign':atomic(r/'assignment.json',q['assignment']);return {'assigned':True}
 if op=='ack':
  if (r/'assignment.json').exists():
   assert json.loads((r/'assignment.json').read_text())['lease']==q['lease'];(r/'assignment.json').unlink()
  return {'acknowledged':True}
 if op=='drain':(r/'drain').touch();return {'draining':True}
 if op=='stop':subprocess.run(['sudo','-n','systemctl','stop','gemma-deepscaler-'+q['session']],capture_output=True,timeout=60);return {'stopped':True}
 raise ValueError(op)
if __name__=='__main__':print(json.dumps(main(json.load(sys.stdin))))
