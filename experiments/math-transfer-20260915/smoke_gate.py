"""Fail-closed smoke validation and sequential production submission for one claim."""
import json,time,subprocess,shlex,hashlib,os
from pathlib import Path
from monitor import ssh,atomic,Database,ExternalRuns
from eval_qwen import number,equivalent
R=Path(__file__).parent

def command(tpu,cmd):
 return subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',tpu,'--zone=us-east5-b','--project=vision-mix','--worker=0','--command='+cmd],check=True,capture_output=True,text=True,timeout=150)

def launch(tpu,variant,mode):
 name=f'math-transfer-qwen-{variant}-{mode}-20260915'
 command(tpu,'systemd-run --user --unit='+name+' --collect --property=WorkingDirectory='+str(R)+' /usr/bin/python3 '+str(R/'wrapper.py')+' '+variant+' '+mode)
 atomic(R/'continuation-status.json',{'phase':'PROCESS_SUBMITTED','variant':variant,'mode':mode,'unit':name,'observed_at':time.time()})

def await_exit(tpu,r,variant,phase):
 while True:
  x=ssh(tpu,"import pathlib,json; p=pathlib.Path("+repr(str(R/'wrapper-status.json'))+");print(p.read_text() if p.exists() else '{}')")
  assert not x or x['run_id']==r['run_id']
  if x.get('variant')==variant and x.get('phase')=='FAILED':raise RuntimeError('Wrapper failed: '+json.dumps(x))
  if x.get('variant')==variant and x.get('phase')==phase and x.get('exit_code')==0:return x
  time.sleep(60)

def review(tpu,r,v):
 code="""import pathlib,json,subprocess,sys,hashlib,importlib.metadata
R=pathlib.Path(ROOT_VALUE);sys.path.insert(0,str(R/'scoring-deps'))
from transformers import AutoTokenizer
p=json.loads((R/('qwen-'+VARIANT_VALUE)/'protocol.json').read_text());cfg=json.loads((R/('qwen-'+VARIANT_VALUE)/'resolved-config.json').read_text())
rows=[json.loads(l) for l in (R/('qwen-'+VARIANT_VALUE)/'batch-0000.jsonl').read_text().splitlines()]
t=AutoTokenizer.from_pretrained(R/'qwen-assets',local_files_only=True)
assert len(rows)==8 and [x['index'] for x in rows]==list(range(8))
for x in rows:
 assert t.decode(x['completion_token_ids'],skip_special_tokens=True)==x['generated_text']
 assert x['prompt'].endswith('<|im_start|>assistant\\n<think>\\n')
 assert x['prompt_length']==len(t(x['prompt'],add_special_tokens=False)['input_ids'])<=2048
 assert x['protocol_hash']==p['protocol_hash']
 assert x['generated_text'].strip() and len(x['completion_token_ids'])>0
 assert all(k not in p['stop_token_ids'] for k in x['completion_token_ids'])
 assert (x['finish_reason']=='stop' and x['stop_token_id'] in p['stop_token_ids']) or (x['finish_reason']=='length' and len(x['completion_token_ids'])==2048)
 assert 'Please reason step by step, and put your final answer within \\\\boxed{}.' in x['prompt']
versions={k:importlib.metadata.version(k) for k in p['scoring_versions']};assert versions==p['scoring_versions']
assert cfg['max_prefill_predict_length']==2048 and cfg['max_target_length']==4096
assert cfg['ici_expert_parallelism']==8 and cfg['ici_tensor_parallelism']==1 and cfg['quantize_kvcache']==False
assert 'bfloat16' in str(cfg['dtype']) and 'bfloat16' in str(cfg['weight_dtype'])
assert cfg['decode_sampling_strategy']=='greedy'
f=subprocess.run(['sudo','-n','fuser',*[f'/dev/vfio/{i}' for i in range(8)]],capture_output=True,text=True);assert f.returncode==1 and not f.stdout.strip() and not f.stderr.strip()
print(json.dumps({'rows':rows,'protocol':p,'runtime_checks_passed':True,'all_devices_idle':True}))""".replace('ROOT_VALUE',repr(str(R))).replace('VARIANT_VALUE',repr(v))
 # Use runtime Python for tokenizer import; monitor.ssh normally uses system Python.
 code='import subprocess,json; r=subprocess.run('+repr(['/home/rebecca/qwen35-gsm8k-eval-20260911/.venv/bin/python','-c',code])+',capture_output=True,text=True); assert r.returncode==0,r.stderr; print(r.stdout)'
 report=ssh(tpu,code);p=report['protocol'];expected=json.loads((R/('qwen-'+v)/'protocol.json').read_text());assert p==expected
 data=json.loads((R/'test.json').read_text())
 for x in report['rows']:
  assert x['question']==data[x['index']]['question'] and x['reference']==data[x['index']]['answer']
  pred=number(x['generated_text']);gold=number(x['reference']);assert gold
  assert equivalent(pred,gold)==x['correct']
  assert (None if not pred else str(pred))==x['predicted_number']
 assert any(x['predicted_number'] is not None for x in report['rows']),'All smoke answers unparsed; manual investigation required'
 atomic(R/('qwen-'+v)/'smoke-review-evidence.json',report)
 receipt={'approved_for_full':True,'protocol_hash':p['protocol_hash'],'review_type':'automated rendered-prompt, decoded-text, native-stop, completion-slicing, runtime-config, and independent mathematical-scoring checks','reviewed_at':time.time(),'examples':8,'correct':sum(x['correct'] for x in report['rows']),'truncated':sum(x['finish_reason']=='length' for x in report['rows'])}
 atomic(R/('qwen-'+v)/'smoke-reviewed.json',receipt)
 command(tpu,'python3 -c '+shlex.quote('import pathlib; pathlib.Path('+repr(str(R/('qwen-'+v)/'smoke-reviewed.json'))+').write_text('+repr(json.dumps(receipt))+')'))
 return receipt

def main():
 while not (R/'.claim.json').exists():time.sleep(30)
 r=json.loads((R/'.claim.json').read_text());tpu=r['identity']['tpu_name']
 try:
  for v in ['base','sft']:
   if v=='sft':launch(tpu,v,'smoke')
   await_exit(tpu,r,v,'SMOKE_GENERATED');review(tpu,r,v)
  for v in ['base','sft']:
   assert next(x for x in ExternalRuns(Database()).rows(r['experiment_id']) if x['run_id']==r['run_id'])['state'] in ['LAUNCHING','RUNNING','UNKNOWN']
   launch(tpu,v,'full');await_exit(tpu,r,v,'COMPLETE')
  atomic(R/'continuation-status.json',{'phase':'GENERATION_COMPLETE_FINALIZATION_PENDING','observed_at':time.time()})
 except Exception as e:
  atomic(R/'continuation-status.json',{'phase':'BLOCKED','error':repr(e),'observed_at':time.time()});raise
if __name__=='__main__':main()
