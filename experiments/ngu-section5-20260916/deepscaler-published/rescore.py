import sys,json,hashlib,time,os,sqlite3
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'aime2025'))
from score_upstream_class import MathVerifier,source

def grade(item):
 i,label,texts,published=item
 v=MathVerifier()
 scores=[int(v(tokenized_prediction=[],prediction=s,label=str(label)).score) for s in texts]
 return i,published,scores

def main():
 metadata=json.loads((ROOT/'metadata.json').read_text())
 files=[ROOT/Path(s['rfilename']).name for s in metadata['siblings'] if s['rfilename'].endswith('.parquet')]
 db=sqlite3.connect(ROOT/'scores.sqlite3')
 db.execute('create table if not exists scores (row_index integer primary key,published integer,scores text,correct integer)')
 done={x[0] for x in db.execute('select row_index from scores')}
 counts=[];settings={};jobs=[];index=0
 for f in files:
  for batch in pq.ParquetFile(f).iter_batches(batch_size=100):
   for row in batch.to_pylist():
    counts.append(row['pass_count'])
    for k,v in row.items():
     if k.startswith('generator_'):settings.setdefault(k,set()).add(str(v))
    if index not in done:jobs.append((index,row['ground_truth'],row['completions'],row['pass_count']))
    index+=1
 manifest={'dataset':metadata['id'],'revision':metadata['sha'],'problems':index,'total_responses':index*32,'settings':{k:sorted(v) for k,v in settings.items()},'scorer':'Original upstream MathVerifier class and math_utils; see score_upstream_class.py','scorer_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'dataset_files':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}
 (ROOT/'scoring-manifest.json').write_text(json.dumps(manifest,indent=2))
 published={'correct':sum(counts),'total':index*32,'pass_at_1':sum(counts)/(index*32),'problems_solved':sum(c>0 for c in counts),'pass_at_32':sum(c>0 for c in counts)/index,'histogram':{str(i):counts.count(i) for i in range(33)}}
 (ROOT/'published-summary.json').write_text(json.dumps(published,indent=2));print('Published',published,flush=True)
 def progress(final=False):
  n,c,p,mis,sol=db.execute('select count(*),sum(correct),sum(published),sum(correct!=published),sum(correct>0) from scores').fetchone()
  out={'phase':'COMPLETE' if final else 'SCORING','at':time.time(),'problems_scored':n,'problems_total':index,'correct':c or 0,'responses_scored':n*32,'pass_at_1':c/(n*32) if n else None,'published_correct_for_scored':p,'per_problem_mismatches':mis or 0,'problems_solved':sol,'manifest':'scoring-manifest.json'}
  tmp=ROOT/'status.tmp';tmp.write_text(json.dumps(out,indent=2));tmp.replace(ROOT/'status.json')
  if final:(ROOT/'final-summary.json').write_text(json.dumps(out,indent=2))
  print(json.dumps(out),flush=True)
 progress()
 with ProcessPoolExecutor(max_workers=min(16,os.cpu_count() or 8)) as pool:
  for j,(i,p,scores) in enumerate(pool.map(grade,jobs,chunksize=1)):
   db.execute('insert into scores values (?,?,?,?)',(i,p,json.dumps(scores),sum(scores)))
   db.commit()
   if j%25==0:progress()
 progress(True)
 with (ROOT/'per-response-scores.jsonl').open('w') as f:
  for i,p,s,c in db.execute('select * from scores order by row_index'):
   f.write(json.dumps({'row_index':i,'published_correct':p,'correct':c,'scores':json.loads(s)})+'\n')
if __name__=='__main__':main()
