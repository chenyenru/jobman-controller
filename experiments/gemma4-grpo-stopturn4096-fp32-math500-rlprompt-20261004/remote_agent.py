"""Narrow worker control protocol; assignments contain data, never shell code."""
import json,sys,subprocess,pathlib,time,os,glob
P=pathlib.Path('/home/rebecca/gemma4-grpo-stopturn4096-fp32-math500-rlprompt-20261004');RT='/home/rebecca/gemma4-cot6144-eval-runtime'
def atomic(p,v):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(v));t.replace(p)
def idle(expected=8):
 d=glob.glob('/dev/vfio/[0-9]*');p=subprocess.run(['sudo','-n','fuser',*d],capture_output=True,text=True)
 return dict(idle=len(d)==expected and p.returncode==1 and not p.stdout and not p.stderr,devices=len(d),pids=p.stdout)
def main(q):
 op=q['op']
 if op=='idle':return idle(q.get('devices_expected',8))
 r=P/'workers'/q['session'];assert r.parent==P/'workers' and '/' not in q['session']
 if op=='launch':
  assert idle(q.get('devices_expected',8))['idle'],'Devices not idle'
  r.mkdir(parents=True,exist_ok=False)
  source=pathlib.Path('/home/rebecca/gemma4-cot6144-eval-20260919')
  for name in ['tokenizer','gsm8k.json','math500.json','gsm8k-source.json','math500-source.json','chat_template.jinja','scoring_worker.py','scoring-versions.json','scoring-deps']:
   assert (source/name).exists(),name;(r/name).symlink_to(source/name)
  for name,value in q['files'].items():
   assert '/' not in name;(r/name).write_text(value)
  atomic(r/'task.json',q['task'])
  if q.get('receipts'):atomic(r/'upload-receipts.json',q['receipts'])
  unit='gemma-minishard-'+q['session'];env={'JAX_PLATFORMS':'tpu','TOKENIZERS_PARALLELISM':'false','TPU_NAME':q['tpu'],'TPU_ZONE':q['task'].get('zone','europe-west4-a'),'TPU_WORKER_COUNT':str(q['task'].get('process_count',1)),'COT_WORKER_INDEX':str(q.get('worker_index',0)),'PYTHONUNBUFFERED':'1','WANDB_MODE':'online','WANDB_RESUME':'allow'}
  cmd=['sudo','-n','systemd-run','--collect','--uid=rebecca','--unit='+unit,'--property=WorkingDirectory='+str(r),'--property=LimitMEMLOCK=infinity','--property=LimitNOFILE=1048576']+['--setenv='+k+'='+v for k,v in env.items()]
  _unit=next(x.split('=',1)[1] for x in cmd if x.startswith('--unit='))
  subprocess.run((['sudo','-n'] if 'sudo' in cmd else [])+['systemctl']+(['--user'] if '--user' in cmd else [])+['reset-failed',_unit],capture_output=True,text=True)
  cmd += ['python3',str(source/'tracked_entry.py'),'--log',str(r/'eval.log'),'--status',str(r/'worker.status.json'),'--run-id',q['run_id'],'--job-id',q['experiment'],'--worker','0','--total-steps',str(q['task']['total']),'--wandb-project','gsm8k-grpo-maxtext-tunix','--wandb-run-name',q['task']['wandb_id'],'--',RT+'/venv/bin/python','-u',str(r/'evaluate.py')]
  p=subprocess.run(cmd,capture_output=True,text=True,timeout=30);assert p.returncode==0,p.stderr
  return dict(unit=unit,root=str(r),started_at=time.time())
 if op=='poll':
  v={n:json.loads((r/n).read_text()) if (r/n).exists() else None for n in ['worker.status.json','progress.json','result-ref.json','assignment.json','wandb.json']}
  if not v.get('result-ref.json') and (r/'result.json').exists():
   v['result.json']=json.loads((r/'result.json').read_text())
  v['active']=subprocess.run(['systemctl','is-active','--quiet','gemma-minishard-'+q['session']]).returncode==0
  if not v['active']:v['tail']=(r/'eval.log').read_text()[-6000:] if (r/'eval.log').exists() else ''
  return v
 if op=='archive':
  import tarfile,hashlib,urllib.request
  from google.cloud import storage
  receipt=r/'durable-results.json'
  if receipt.exists():return json.loads(receipt.read_text())
  zone=urllib.request.urlopen(urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'})).read().decode().split('/')[-1]
  region=zone.rsplit('-',1)[0];assert region in ['europe-west4','us-east5','us-central1']
  b=storage.Client().bucket({'europe-west4':'rebecca_europe_west4','us-east5':'rebecca_east5','us-central1':'rebecca_central1'}[region]);b.reload();assert b.location.upper()==region.upper()
  f=r/'results.tar'
  with tarfile.open(f,'w') as t:
   for name in ['gsm8k','math500','task.json','checkpoint-source.json','wandb.json','resolved-config.json','evaluate.py','progress.json']:
    if (r/name).exists():t.add(r/name,arcname=name)
  digest=hashlib.file_digest(f.open('rb'),'sha256').hexdigest();name='afterpretraining/evaluations/gemma4-grpo-stopturn4096-fp32-math500-rlprompt-20261004/'+q['session']+'/'+digest+'.tar';blob=b.blob(name);blob.upload_from_filename(str(f),if_generation_match=0,checksum='crc32c',timeout=180);blob.reload()
  v=dict(uri='gs://'+b.name+'/'+name,sha256=digest,bytes=blob.size,generation=blob.generation);atomic(receipt,v);return v
 if op=='assign':atomic(r/'assignment.json',q['assignment']);return {'assigned':True}
 if op=='ack':
  if (r/'assignment.json').exists():
   assert json.loads((r/'assignment.json').read_text())['lease']==q['lease'];(r/'assignment.json').unlink()
  return {'acknowledged':True}
 if op=='drain':(r/'drain').touch();return {'draining':True}
 raise ValueError(op)
if __name__=='__main__':print(json.dumps(main(json.load(sys.stdin))))
