import json,numpy as np
D=json.load(open('/home/rebecca/geo3k-8b-v2-v5p64-20261010/analysis/v2-rollout-samples.json'))
PL={int(k):v for k,v in json.load(open('prompt_lens.json')).items()}
steps=sorted({r[0] for r in D})
def host_rows(st,h):
    rows=[r for r in D if r[0]==st][h*48:(h+1)*48]
    return [(PL[q],l) for _,q,resp in rows for _,l in resp]
def micro_req(rows,P,trim):
    out=[]
    for u in range(4):
        rs=rows[u*96:(u+1)*96]
        idx=sorted(range(96),key=lambda i:(-rs[i][1],i))
        specs=[idx[i:i+2] for i in range(0,96,2)]
        specs.sort(key=lambda s:(-max(rs[i][1] for i in s),s[0]))
        for s in specs:
            p=P if not trim else int(np.ceil(max(rs[i][0] for i in s)/trim)*trim)
            out.append(p+max(rs[i][1] for i in s))
    return np.array(out)
def bucket(x,B): return min(b for b in B if b>=x)
def run(P,B,trim=0,f=0.2):
    cost=[];eff=[]
    for st in steps:
        hs=[host_rows(st,h) for h in range(8)]
        req=np.max([micro_req(r,P,trim) for r in hs],axis=0)  # global max per micro index
        bk=np.array([bucket(x,B) for x in req])
        cost.append(np.sum(f+(1-f)*bk/5120))
        real=np.mean([sum(p+l for p,l in r) for r in hs]);eff.append(real/(2*bk.sum()))
    return np.mean(cost),np.mean(eff)
B0=[2048,3072,4096,5120]
for f in (0.0,0.2,0.35):
    base,e0=run(1024,B0,f=f)
    print(f'--- fixed-cost fraction f={f}: baseline P=1024 buckets {B0}: cost {base:.1f}, token efficiency {e0:.3f}')
    for name,P,B,trim in [('trim per micro (128), same buckets',1024,B0,128),
                          ('P=384, same buckets',384,B0,0),
                          ('P=384, buckets 1024..4608/512 (8)',384,[1024,1536,2048,2560,3072,3584,4096,4608],0),
                          ('P=384, buckets 1536,2560,3584,4608 (4)',384,[1536,2560,3584,4608],0),
                          ('P=384, buckets 1024,2048,3072,4096,4608 (5)',384,[1024,2048,3072,4096,4608],0),
                          ('trim per micro(128), buckets 1024..4608/512',1024,[1024,1536,2048,2560,3072,3584,4096,4608,5120],128)]:
        c,e=run(P,B,trim,f);print(f'  {name:48s} cost {c:6.1f} ({100*(c/base-1):+.1f}%) eff {e:.3f}')
