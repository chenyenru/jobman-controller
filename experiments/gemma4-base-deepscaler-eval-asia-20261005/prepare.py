"""Normalize the pinned DeepScaleR test sets (agentica-project/rllm @ COMMIT, rllm/data/test/math/*.json) into data/<key>.json.

Rows keep the original order (index = position in the source file), the original problem text and the original answer field
(a string, or a list of acceptable answers for some OlympiadBench rows). No rows are dropped or edited.
"""
import hashlib,json
from pathlib import Path
P=Path(__file__).parent;SRC=P/'deepscaler-src'
DATASETS=['aime','amc','math','minerva','olympiad_bench']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 commit=(SRC/'COMMIT').read_text().strip();out=P/'data';out.mkdir(exist_ok=True);sources={}
 for key in DATASETS:
  src=SRC/'rllm/data/test/math'/(key+'.json');raw=json.loads(src.read_text())
  rows=[]
  for i,x in enumerate(raw):
   assert isinstance(x['problem'],str) and x['problem'].strip(),(key,i)
   assert x.get('answer') not in (None,'',[]),(key,i)
   rows.append(dict(index=i,problem=x['problem'],answer=x['answer']))
  path=out/(key+'.json');path.write_text(json.dumps(rows,ensure_ascii=False,indent=1)+'\n')
  sources[key]=dict(repo='https://github.com/agentica-project/rllm',commit=commit,path=f'rllm/data/test/math/{key}.json',source_sha256=sha(src),rows=len(rows),normalized_sha256=sha(path),selection='all rows, original order')
 (out/'source.json').write_text(json.dumps(sources,indent=1)+'\n')
 print(json.dumps({k:v['rows'] for k,v in sources.items()}))
if __name__=='__main__':main()
