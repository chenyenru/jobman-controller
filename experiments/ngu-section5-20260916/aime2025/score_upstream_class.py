import ast, asyncio, dataclasses, hashlib, json, re, sys
from abc import ABC, abstractmethod
from typing import Any
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent
REPO=ROOT.parent/'upstream'
sys.path.insert(0,str(REPO))
from open_instruct.math_utils import get_unnormalized_answer,hendrycks_is_equiv,is_equiv,last_boxed_only_string,normalize_final_answer,remove_boxed
source=REPO/'open_instruct/ground_truth_utils.py'
# Execute original class AST nodes without rewriting their code or importing unrelated RL/judge dependencies.
names={'VerifierConfig','VerificationResult','VerifierFunction','MathVerifier'}
tree=ast.parse(source.read_text(),filename=str(source))
selected=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in names]
assert len(selected)==4
exec(compile(ast.Module(body=selected,type_ignores=[]),str(source),'exec'),globals())
def grade(item):
 p,i,text,label=item
 return {'problem_idx':p,'completion_index':i,'score':MathVerifier()(tokenized_prediction=[],prediction=text,label=str(label)).score}
if __name__=='__main__':
 rows=json.loads((ROOT/'aime-2025-openinstruct-qwen3-4b-base-32samples-rows.json').read_text())
 jobs=[(r['problem_idx'],i,s,r['ground_truth']) for r in rows for i,s in enumerate(r['completions'])]
 with ProcessPoolExecutor(max_workers=8) as pool:
  scored=[]
  for result in pool.map(grade,jobs,chunksize=1):
   scored.append(result)
   if len(scored)%32==0:print('Scored',len(scored),flush=True)
 per=[{'problem_idx':r['problem_idx'],'published_correct':r['pass_count'],'upstream_correct':sum(s['score'] for s in scored if s['problem_idx']==r['problem_idx'])} for r in rows]
 out={'scorer':'unmodified upstream MathVerifier class, loaded via AST with original base classes and upstream math_utils imports','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'correct':sum(s['score'] for s in scored),'total':len(scored),'per_problem':per,'responses':scored}
 out['pass_at_1']=out['correct']/out['total']
 out['per_problem_mismatches']=sum(p['published_correct']!=p['upstream_correct'] for p in per)
 (ROOT/'upstream-class-scores.json').write_text(json.dumps(out,indent=2))
 print(json.dumps({k:v for k,v in out.items() if k not in ['per_problem','responses']}))
