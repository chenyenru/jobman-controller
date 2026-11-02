import sys,json,hashlib,collections,dataclasses
from pathlib import Path
import pyarrow.parquet as pq
sys.path.insert(0,'/home/rebecca/repo/AfterPretraining')
from data.answers import extract_final_answer,answers_equivalent,normalize_answer
P=Path(__file__).resolve().parent
rows=pq.read_table(P/'train-00000-of-00001.parquet').to_pylist()
counts=collections.Counter();exceptions=[];results=[]
for i,r in enumerate(rows):
 c=r['canonical_reasoning'];gold=r['reference_answer'];problem=r['problem']
 final=extract_final_answer(r['cot'],problem=problem); reasoning=extract_final_answer(c,problem=problem)
 checks={'target_matches_gold':answers_equivalent(final.raw,gold,problem=problem),'reasoning_matches_gold':answers_equivalent(reasoning.raw,gold,problem=problem),'reasoning_matches_target':answers_equivalent(reasoning.raw,final.raw,problem=problem),'format_valid':r['cot']==f"<think>\n{c.strip()}\n</think>\n{r['canonical_final_answer'].strip()}",'messages_match':r['messages'][-1]=={'role':'assistant','content':r['cot']},'reasoning_nonempty':bool(c.strip()),'gold_nonempty':bool(gold.strip()),'reference_solution_present':bool((r['reference_solution'] or '').strip())}
 counts.update(k for k,v in checks.items() if v)
 item={'row':i,'id':r['id'],'gold':gold,'reasoning_answer':dataclasses.asdict(reasoning),'target_answer':dataclasses.asdict(final),'checks':checks}
 results.append(item)
 if not all(checks[k] for k in ['target_matches_gold','reasoning_matches_gold','reasoning_matches_target','format_valid','messages_match']):exceptions.append({**item,'problem':problem,'reasoning':c,'reference_solution':r['reference_solution']})
 if i%1000==0: print(i,dict(counts),flush=True)
sha=hashlib.sha256((P/'train-00000-of-00001.parquet').read_bytes()).hexdigest()
summary={'revision':json.loads((P/'metadata.json').read_text())['sha'],'rows':len(rows),'unique_ids':len({r['id'] for r in rows}),'sha256':sha,'manifest_hash_matches':sha==json.loads((P/'manifest.json').read_text())['files']['train-00000-of-00001.parquet']['sha256'],'counts':dict(counts),'exception_rows':len(exceptions),'verifier_source_sha256':hashlib.sha256(Path('/home/rebecca/repo/AfterPretraining/data/answers.py').read_bytes()).hexdigest(),'scope':'Answer equivalence only; not stepwise proof checking. Nonmatches require review.'}
(P/'audit-summary.json').write_text(json.dumps(summary,indent=2))
(P/'exceptions.json').write_text(json.dumps(exceptions,indent=2))
(P/'row-results.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in results))
print(json.dumps(summary,indent=2))
for e in exceptions:print(e['row'],e['id'],repr(e['gold']),repr(e['reasoning_answer']['raw']),e['checks'])
