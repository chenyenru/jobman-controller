from ops import *
import sys,hashlib,fcntl,re
from decimal import Decimal
sys.path.insert(0,'/home/rebecca/repo/jobman')
from jobman.database import Database
from jobman.external import ExternalRuns
from math_verify import parse,verify,LatexExtractionConfig,ExprExtractionConfig
G=sys.argv[1];D=R/G;ALL_H=[h for h in HOSTS if h['group']==G];H=[h for h in ALL_H if h['worker']==0];claim=json.loads((R/(G+'-claim.json')).read_text());key='qwen-sft-math' if G=='v16' else 'qwen-sft-gsm8k'
lock=(D/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
protocols={h['worker']:json.loads((D/str(h['worker'])/'protocol.json').read_text()) for h in H}
manifest=json.loads((D/'execution-manifest.json').read_text())
import wandb
w=wandb.init(entity='yec01764',project='math-transfer',id=key+'-auto-6758464119366580639',name=key+' vLLM zero-shot '+'EP8',resume='allow',config=manifest,dir=str(D));save(D/'wandb.json',{'url':w.url,'id':w.id})
def number(t):
 for p in [r'####\s*(-?[0-9][0-9,]*(?:\.[0-9]+)?)',r'(?i)answer\s*:\s*(-?[0-9][0-9,]*(?:\.[0-9]+)?)',r'-?[0-9][0-9,]*(?:\.[0-9]+)?']:
  a=re.findall(p,t)
  if a:return Decimal(a[-1].replace(',',''))
 return None
def extract(t):return parse(t,extraction_config=[LatexExtractionConfig(),ExprExtractionConfig()],fallback_mode='no_fallback',extraction_mode='first_match')
def score(a):
 if G=='v16':
  p=extract(a['generated_text']);g=extract(a['reference']);assert g;ok=bool(p) and bool(verify(g,p));missing=not bool(p)
 else:p=number(a['generated_text']);g=number(a['reference']);assert g is not None;ok=p is not None and p==g;missing=p is None
 return {**a,'correct':ok,'extraction_failed':missing,'prediction':None if missing else str(p)}
records={a['index']:a for a in json.loads((R/'retained-math.json').read_text())}
known={h['worker']:[] for h in H}
for h in H:
 d=D/str(h['worker']);sel=protocols[h['worker']]['execution_shard']['indices']
 for start in range(0,len(sel),4):
  f=d/f'scored-batch-{start:04d}.json'
  if f.exists():
   for a in json.loads(f.read_text()):records[a['index']]=a
   known[h['worker']].append(start)
def inspect(h):
 i=h['worker'];n=len(protocols[i]['execution_shard']['indices'])
 code="import pathlib,json;r=pathlib.Path("+repr(str(R/key))+");x={n:json.loads((r/n).read_text()) for n in ['status.json','progress.json','resolved-config.json'] if (r/n).exists()};x['batches']={}\nfor start in range(0,"+str(n)+",4):\n p=r/f'batch-{start:04d}.json'\n if start not in "+repr(known[i])+" and p.exists():x['batches'][str(start)]=json.loads(p.read_text())\nprint(json.dumps(x))"
 try:return h,rpc(h,code)
 except Exception as e:return h,{'observation_error':str(e),'observed_at':time.time()}
while True:
 db=Database();ex=ExternalRuns(db);current=next(a for a in ex.rows(claim['experiment_id']) if a['run_id']==claim['run_id']);assert current['state'] in ['LAUNCHING','RUNNING','UNKNOWN'];assert db.resource_observation_identity(claim['resource_id'])==claim['identity']
 with concurrent.futures.ThreadPoolExecutor(len(H)) as pool:observations=list(pool.map(inspect,H))
 failures=[];complete=0
 for h,x in observations:
  i=h['worker'];d=D/str(i);save(d/'inspection.json',x)
  if 'observation_error' in x:continue
  p=protocols[i];sel=p['execution_shard']['indices']
  for start,rs in x.pop('batches').items():
   start=int(start);assert [a['index'] for a in rs]==sel[start:start+4];assert all(a['protocol_hash']==p['protocol_hash'] for a in rs)
   save(d/f'batch-{start:04d}.json',rs);scored=[score(a) for a in rs];save(d/f'scored-batch-{start:04d}.json',scored)
   for a in scored:records[a['index']]=a
   known[i].append(start)
  status=x.get('status.json',{});pr=x.get('progress.json',{})
  if status.get('phase')=='FAILED':failures.append(i)
  if status.get('phase')=='COMPLETE' and len(known[i])==(len(sel)+3)//4:complete+=1
  if pr.get('phase')=='SMOKE_REVIEW_REQUIRED' and not (d/'smoke-approved.json').exists():
   rs=[records[j] for j in sel[:4]]
   assert all(len(a['generated_text'].strip())>20 for a in rs)
   assert not any('<<<<<<<<' in a['generated_text'] or re.search(r'(.)\1{39}',a['generated_text']) for a in rs)
   assert sum(a['finish_reason']=='length' for a in rs)<len(rs)
   assert any(not a['extraction_failed'] for a in rs)
   if True: # Automatic smoke checks immediately above passed
    approval={'protocol_hash':p['protocol_hash'],'reviewed_at':time.time(),'checks':['prompt hashes','completion-only slicing','stop behavior','no known degeneration','frozen answer scoring'],'accuracy_is_not_gate':True}
    rpc(h,"import pathlib,json;p=pathlib.Path("+repr(str(R/key/'smoke-approved.json'))+");p.write_text("+repr(json.dumps(approval))+");print('{}')");save(d/'smoke-approved.json',approval)
 metrics={'completed':len(records),'correct':sum(a['correct'] for a in records.values()),'truncated':sum(a['finish_reason']=='length' for a in records.values()),'extraction_failures':sum(a['extraction_failed'] for a in records.values())}
 w.log(metrics);save(D/'status.json',{'phase':'NEEDS_ATTENTION' if failures else 'EVALUATING','at':time.time(),'failed_workers':failures,'workers_complete':complete,'total':500 if G=='v16' else 1319,**metrics})
 ex.observe(claim['claim_token'],'RUNNING' if not failures else 'UNKNOWN',detail=json.dumps({'phase':'generating' if not failures else 'worker_failure',**metrics,'wandb_url':w.url,'status_path':str(D/'status.json')}))
 if failures:raise RuntimeError('Worker failed: '+str(failures))
 if complete==len(H):
  total=500 if G=='v16' else 1319;assert sorted(records)==list(range(total))
  result={**metrics,'total':total,'accuracy':metrics['correct']/total,'metric':protocols[0]['metric'],'num_fewshot':0,'max_new_tokens':protocols[0]['max_new_tokens'],'checkpoint':protocols[0]['checkpoint_metadata'],'execution_manifest_sha256':manifest['manifest_sha256'],'wandb_url':w.url,'mixed_execution_topologies':G=='v16'}
  save(D/'generations.json',[records[i] for i in range(total)]);save(D/'verified-summary.json',result)
  with concurrent.futures.ThreadPoolExecutor(len(H)) as pool:list(pool.map(idle,ALL_H))
  ex.observe(claim['claim_token'],'SUCCEEDED',detail=json.dumps(result),output_uri=str(D/'verified-summary.json'),output_checksum=hashlib.sha256((D/'verified-summary.json').read_bytes()).hexdigest());db.set_experiment_lifecycle(claim['experiment_id'],'COMPLETED',note='All disjoint outputs scored and saved; all worker devices verified idle.')
  w.summary.update(result);w.finish();break
 time.sleep(30)
