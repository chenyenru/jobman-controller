import sys,json,time,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pyarrow.parquet as pq
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'aime2025'))
from score_upstream_class import grade,source
if __name__=='__main__':
 rows=[]
 for year in [2024,2025]:
  for i,r in enumerate(pq.read_table(R/f'test_{year}-00000-of-00001.parquet').to_pylist()):
   r['id']=f'{year}:{i}';r['year']=year;rows.append(r)
 jobs=[(r['id'],i,s,r['ground_truth']) for r in rows for i,s in enumerate(r['completions'])]
 out=[]
 with ProcessPoolExecutor(max_workers=8) as pool:
  for s in pool.map(grade,jobs,chunksize=1):
   out.append(s)
   if len(out)%256==0:print('Scored',len(out),flush=True)
 per=[{'id':r['id'],'year':r['year'],'published':r['pass_count'],'correct':sum(s['score'] for s in out if s['problem_idx']==r['id']),'n':len(r['completions'])} for r in rows]
 summary={}
 for year in [2024,2025,'combined']:
  group=[p for p in per if year=='combined' or p['year']==year]
  c=sum(p['correct'] for p in group);n=sum(p['n'] for p in group)
  summary[str(year)]={'correct':c,'total':n,'pass_at_1':c/n,'mismatches':sum(p['correct']!=p['published'] for p in group)}
 result={'summary':summary,'per_problem':per,'responses':out,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'dataset_revision':json.loads((R/'metadata.json').read_text())['sha'],'settings':{k:v for k,v in rows[0].items() if k.startswith('generator_')}}
 (R/'scores.json').write_text(json.dumps(result,indent=2))
 print(json.dumps(summary),flush=True)
