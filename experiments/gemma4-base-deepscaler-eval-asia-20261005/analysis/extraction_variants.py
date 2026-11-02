"""Compare answer-extraction rules on collected generations (analysis only; production grading is unchanged)."""
import json,glob,subprocess,collections,concurrent.futures
from pathlib import Path
P=Path(__file__).parent.parent
ans={(k,r['index']):r['answer'] for k in ['aime','amc','math','minerva','olympiad_bench'] for r in json.load(open(P/f'data/{k}.json'))}
rows=[(f.split('/')[-2],x) for f in sorted(glob.glob(str(P/'results/*/batch-*.json'))) for x in json.load(open(f))['rows']]
def boxes(t):
 out=[];i=0
 while True:
  j=t.find('\\boxed',i)
  if j<0:return out
  k=t.find('{',j)
  if k<0:return out
  d=0;e=k
  while e<len(t):
   d+=t[e]=='{';d-=t[e]=='}'
   if d==0:break
   e+=1
  out.append(t[k+1:e]);i=e+1
V={'last (DeepScaleR, current)':lambda b:b[-1] if b else None,'last non-empty':lambda b:([x for x in b if x.strip()] or [None])[-1],'first non-empty':lambda b:([x for x in b if x.strip()] or [None])[0]}
reqs=[dict(id=f'{v}|{k}|{n}',text=('\\boxed{'+p+'}') if p is not None else '',answer=ans[(k,x['index'])]) for v,fn in V.items() for n,(k,x) in enumerate(rows) for p in [fn(boxes(x['generated_text']))]]
chunks=[reqs[i::8] for i in range(8)]
def run(c):return [json.loads(l) for l in subprocess.run([str(P/'score-venv/bin/python'),str(P/'score.py')],input=''.join(json.dumps(r)+'\n' for r in c),capture_output=True,text=True).stdout.splitlines()]
with concurrent.futures.ThreadPoolExecutor(8) as ex:out=[o for r in ex.map(run,chunks) for o in r]
c=collections.Counter();m=collections.Counter();tot=collections.Counter(k for k,_ in rows)
for o in out:
 v,k,_=o['id'].split('|');c[(v,k)]+=o['correct'];m[(v,k)]+=o['predicted'] in (None,'')
res={v:{k:dict(correct=c[(v,k)],total=tot[k],no_answer=m[(v,k)]) for k in tot} for v in V}
res['samples_last_box_empty_but_nonempty_exists']=sum(1 for _,x in rows for b in [boxes(x['generated_text'])] if b and not b[-1].strip() and any(y.strip() for y in b))
res['samples']=len(rows)
(P/'analysis/extraction_variants.json').write_text(json.dumps(res,indent=1));print(json.dumps(res))
