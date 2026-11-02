from pathlib import Path
P=Path(__file__).parent
s=Path('/home/rebecca/gemma4-cot6144-eval-20260919/evaluate.py').read_text()
s=s.replace('STEP=160',"TASK=json.loads((R/'task.json').read_text())\nSTEP=TASK['step']")
a=s.index("CKPT='");b=s.index('\nREV=',a);s=s[:a]+"CKPT=TASK['checkpoint']"+s[b:]
s=s.replace('def main():\n',"def main():\n if STEP==0:\n  receipts=json.loads((R/'upload-receipts.json').read_text());assert {x['step'] for x in receipts}=={80,160,233} and all(x['integrity_verified'] for x in receipts)\n")
s=s.replace(' specs={}\n'," if STEP==0:overrides+=['checkpoint_storage_use_ocdbt=false','checkpoint_storage_use_zarr3=false']\n specs={}\n")
s=s.replace("for key in ['gsm8k','math500']:","for key in TASK['datasets']:")
s=s.replace("experiment='gemma4-26b-a4b-gsm8k-synthetic-cot6144-sft-20260916'","experiment=TASK['experiment']")
s=s.replace("evaluator_sha256=sha(__file__)","evaluator_sha256=TASK['reference_evaluator_sha256']")
a=s.index("  protocol['protocol_hash']=canonical(protocol)");b=s.index("  atomic(out/'prompt-preview.json'",a)
s=s[:a]+'''  protocol['protocol_hash']=canonical(protocol);out=R/key;out.mkdir(exist_ok=True)
  reference=R/(key+'-reference-protocol.json')
  if reference.exists():
   old=json.loads(reference.read_text())
   # Scheduling/root paths may change; all scientific protocol fields must agree.
   current=dict(protocol);prior=dict(old)
   for v in (current,prior):
    v.pop('protocol_hash',None)
    v['overrides']=[x for x in v['overrides'] if not x.startswith('tokenizer_path=')]
   assert current==prior,'Semantic protocol mismatch while adopting completed results'
   protocol=old
  atomic(out/'protocol.json',protocol)
  atomic(out/'execution-manifest.json',dict(protocol_hash=protocol['protocol_hash'],worker_evaluator_sha256=sha(__file__),scheduling='centrally fenced eight-example minishards',worker=os.environ['TPU_NAME'],task=TASK,created_at=time.time()))
'''+s[b:]
a=s.index(" run=wandb.init(");b=s.index(" atomic(R/'wandb.json'",a)
s=s[:a]+" run=wandb.init(entity='yec01764',project='gemma4-gsm8k-distilled-sft',id=TASK['wandb_id'],name=TASK['wandb_id'],resume='allow',allow_val_change=True,config={k:v[3] for k,v in specs.items()})\n"+s[b:]
a=s.index(' total_done=0;summaries={}');b=s.index('   inputs=[InputData',a)
s=s[:a]+''' total_done=0;seen=set()
 while True:
   status('WAITING_FOR_MINISHARD',completed=total_done,total=TASK['total'])
   assignment=R/'assignment.json'
   while not assignment.exists():
    if (R/'drain').exists():
     status('DRAINED',completed=total_done,total=TASK['total']);run.finish();scorer.terminate();return
    time.sleep(1)
   job=json.loads(assignment.read_text())
   if job['lease'] in seen:time.sleep(1);continue
   key=job['dataset'];start=job['start'];rows,prompts,ids,protocol,out=specs[key]
   assert start%8==0 and 0<=start<len(rows)
   indexes=list(range(start,min(start+BATCH,len(rows))))
   status('EVALUATING',dataset=key,completed=total_done,total=TASK['total'],batch_start=start,lease=job['lease'])
'''+s[b:]
a=s.index("   f=out/f'batch-{start:04d}.jsonl';tmp=");s=s[:a]+'''   f=out/f'batch-{start:04d}.jsonl';tmp=f.with_suffix('.tmp');tmp.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\\n' for x in rs));tmp.replace(f)
   total_done+=len(rs);seen.add(job['lease'])
   correct=sum(x['correct'] for x in rs)
   run.log({key+'/shard_correct':correct,key+'/shard_total':len(rs),key+'/batch_start':start,'completed':total_done})
   atomic(R/'result.json',dict(lease=job['lease'],dataset=key,start=start,rows=rs,protocol=protocol,execution=json.loads((out/'execution-manifest.json').read_text()),wandb_url=run.url,completed_at=time.time()))
   print(f'EVAL_PROGRESS dataset={key} completed={total_done} batch_start={start} correct={correct}',flush=True)
   # Controller acknowledges collection before this worker accepts another lease.
   while assignment.exists() and json.loads(assignment.read_text())['lease']==job['lease']:time.sleep(1)
if __name__=='__main__':main()
'''
(P/'worker.py').write_text(s)
compile(s,str(P/'worker.py'),'exec')
print('Worker built')
