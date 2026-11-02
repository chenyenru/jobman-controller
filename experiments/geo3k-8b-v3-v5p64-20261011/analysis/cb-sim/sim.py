"""Simulate per-host decode time: today's grouped pairs vs continuous batching (CB).
Data: v2 rollout lengths [step, qid, [[correct, len] x 8]]; 48 prompts x 8 gens per host per step.
Cost model (decode-batch/RESULTS.md): step ms = 4.7 + 0.13*B (B=64 measured 13.21). Prefill 64 rows ~3.0 s warm.
"""
import json,sys,numpy as np
D=json.load(open('/home/rebecca/geo3k-8b-v2-v5p64-20261010/analysis/v2-rollout-samples.json'))
MAXNEW=4096
def step_ms(B): return 13.21 if B==64 else 4.7+0.13*B
def prefill_s(K,fixed): return fixed+(3.0-fixed)*K/64
def pairs(lens):  # today: chunks of 64, pairs decoded in lockstep, merge when survivors fit (checked every 256 steps)
    t=0.0
    for p in range(0,len(lens),128):
        a=np.array(lens[p:p+64]);b=np.array(lens[p+64:p+128])
        t+=2*prefill_s(64,0.5)
        # steps until merge: first segment boundary where live(a)+live(b)<=64 (live = len > step)
        s=0;merged=False
        while s<MAXNEW:
            s2=min(s+256,MAXNEW)
            t+=2*(s2-s)*step_ms(64)/1000 if not merged else (s2-s)*step_ms(64)/1000
            s=s2
            live=(a>s).sum()+(b>s).sum()
            if live==0:break
            if not merged and live<=64: merged=True
        # finished when max length reached (loop stops at live==0 or MAXNEW)
    return t
def cb(lens,S,K,seg,fixed):
    q=list(lens);t=0.0;slots=[]  # remaining steps per slot (None=free)
    rem=np.full(S,-1)  # -1 free
    # initial fill
    n=min(S,len(q));t+=prefill_s(K,fixed)*int(np.ceil(n/K));rem[:n]=q[:n];q=q[n:]
    while (rem>0).any() or q:
        # run one segment
        t+=seg*step_ms(S)/1000
        rem=np.where(rem>0,rem-seg,rem);rem=np.where((rem<=0)&(rem!=-1),-1,rem)
        free=np.flatnonzero(rem==-1)
        while q and len(free)>=min(K,len(q)):
            k=min(K,len(q));t+=prefill_s(K,fixed)+0.05
            rem[free[:k]]=q[:k];q=q[k:];free=free[k:]
    return t
def host_lens(step,h):
    rows=[r for r in D if r[0]==step][h*48:(h+1)*48]
    return [l for r in rows for _,l in r[2]]
steps=sorted({r[0] for r in D})
cfgs=[('pairs',None)]+[(f'CB S={S} K={K} seg={seg}',(S,K,seg)) for S in (64,96,128) for K in (8,16,32) for seg in (32,128)]
fixed=float(sys.argv[1]) if len(sys.argv)>1 else 0.5
res={}
for name,c in cfgs:
    per=[]
    for st in steps:
        hs=[pairs(host_lens(st,h)) if c is None else cb(host_lens(st,h),*c,fixed) for h in range(8)]
        per.append((max(hs),np.mean(hs)))
    res[name]=np.array(per)
base=res['pairs'][:,0].mean()
for n,a in res.items(): print(f'{n:28s} slowest-host mean {a[:,0].mean():6.1f} s  host-mean {a[:,1].mean():6.1f}  vs pairs {100*(a[:,0].mean()/base-1):+5.1f}%')
