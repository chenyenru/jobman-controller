import sys,json,concurrent.futures as cf;sys.path.insert(0,'/home/rebecca/geo3k-8b-v2-v5p64-20261010')
from control import *
code=r'''
import json,glob
out=[]
for f in glob.glob("/home/rebecca/geo3k-8b-v2-v5p64-20261010/samples/process_*.jsonl"):
    for l in open(f):
        r=json.loads(l)
        if r.get("run_id")!="qwen3vl-8b-geo3k-v2-v5p64-20261010":continue
        out.append([r["step"],r["source_index"],[[int(x["answer_reward_raw"]>=1),x["completion_token_count"]] for x in r["responses"]]])
print(json.dumps(out))
'''
rows=[]
def get(i):return ssh(i,"python3 - <<'PYEOF'\n"+code+"\nPYEOF",300).stdout
with cf.ThreadPoolExecutor(8) as p:
    for out in p.map(get,range(8)):rows+=json.loads(out)
base=json.load(open('/tmp/claude-1006/-home-rebecca/ca737d3e-dddf-43a4-b7c1-8a8f3d60fd3b/scratchpad/passrate.json'))
import statistics as S,collections
by=collections.defaultdict(list)
for st,q,resp in rows:by[st].append((q,resp))
print('rollout | prompts | observed acc | expected acc (baseline policy) | diff | trunc | len all | len correct | len wrong')
for st in sorted(by):
    obs=[];exp=[];L=[];Lc=[];Lw=[];tr=[]
    for q,resp in by[st]:
        a,b=base[str(q)];exp.append(a/b)
        for c,l in resp:obs.append(c);L.append(l);tr.append(l>=4096);(Lc if c else Lw).append(l)
    o=S.mean(obs);e=S.mean(exp)
    print(f'{st:>3} | {len(by[st])} | {o:.3f} | {e:.3f} | {o-e:+.3f} | {S.mean(tr):.3f} | {S.mean(L):.0f} | {S.median(Lc):.0f} | {S.median(Lw):.0f}')
# paired: questions seen in rollouts 1-4 and again later
first={};later={}
for st in sorted(by):
    for q,resp in by[st]:
        acc=sum(c for c,_ in resp)/len(resp)
        (first if st<=4 and q not in first else later).setdefault(q,acc)
pairs=[(first[q],later[q]) for q in later if q in first]
if pairs:print('paired questions',len(pairs),'epoch1 acc %.3f -> later %.3f'%(S.mean(a for a,_ in pairs),S.mean(b for _,b in pairs)))
json.dump(rows,open('/tmp/claude-1006/-home-rebecca/ca737d3e-dddf-43a4-b7c1-8a8f3d60fd3b/scratchpad/v2_rows.json','w'))
