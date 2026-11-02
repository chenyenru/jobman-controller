import json,urllib.request,hashlib,random,collections,math
from pathlib import Path
import pyarrow.parquet as pq
R=Path(__file__).parent
meta=json.loads((R/'dataset-source.json').read_text());rev=meta['sha'];allrows=[]
for f in sorted(x['rfilename'] for x in meta['siblings'] if '/test-' in x['rfilename']):
 p=R/(f.replace('/','-'))
 if not p.exists():urllib.request.urlretrieve('https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/'+rev+'/'+f,p)
 for i,x in enumerate(pq.read_table(p).to_pylist()):allrows.append(dict(x,source_file=f,source_index=i))
assert len(allrows)==5000
strata=collections.defaultdict(list)
for r in allrows:strata[(r['level'],r['type'])].append(r)
quotas={k:len(v)//10 for k,v in strata.items()}
for k in sorted(strata,key=lambda k:(-(len(strata[k])%10),k))[:500-sum(quotas.values())]:quotas[k]+=1
rng=random.Random(42);selected=[]
for k in sorted(strata):selected.extend(rng.sample(strata[k],quotas[k]))
rng.shuffle(selected)
rows=[dict(index=i,question=r['problem'],answer=r['solution'],level=r['level'],subject=r['type'],source_file=r['source_file'],source_index=r['source_index']) for i,r in enumerate(selected)]
assert len(rows)==500
(R/'test.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
manifest={'dataset':'EleutherAI/hendrycks_math','revision':rev,'split':'test','population':5000,'examples':500,'selection_seed':42,'selection':'proportional stratification by level and subject; floor n/10 plus largest remainders; sorted strata; Python Random(42) sample then shuffle','counts':{str(k):quotas[k] for k in sorted(quotas)},'dataset_content_sha256':hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()}
(R/'selection.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest))
