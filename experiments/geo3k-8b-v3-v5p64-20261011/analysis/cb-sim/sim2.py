import json,sys,numpy as np
exec(open('sim.py').read().split("steps=sorted")[0])
MS={8:5.86,16:7.20,32:8.99,64:13.21}
def sm(B): return MS.get(B,4.7+0.13*B)
def cb2(lens,S,K,seg,fixed,compact,order=None):
    q=list(lens);t=0.0;rem=np.full(S,-1);cur=S
    n=min(S,len(q));t+=prefill_s(K,fixed)*int(np.ceil(n/K));rem[:n]=q[:n];q=q[n:]
    while (rem>0).any() or q:
        t+=seg*sm(cur)/1000
        rem=np.where(rem>0,rem-seg,rem);rem=np.where((rem<=0)&(rem!=-1),-1,rem)
        free=np.flatnonzero(rem==-1)
        while q and len(free)>=min(K,len(q)):
            k=min(K,len(q));t+=prefill_s(K,fixed)+0.05
            rem[free[:k]]=q[:k];q=q[k:];free=free[k:]
        if compact and not q:
            live=rem[rem>0]
            while cur>16 and len(live)<=cur//2:
                cur//=2;t+=0.1
            rem=np.concatenate([live,np.full(cur-len(live),-1)])
    return t
steps=sorted({r[0] for r in D});fixed=0.5
base=np.mean([max(pairs(host_lens(st,h)) for h in range(8)) for st in steps]) if False else None
bp=[];rows=[]
for st in steps: bp.append(max(pairs(host_lens(st,h)) for h in range(8)))
base=np.mean(bp);print('pairs',round(base,1))
for S in (64,96,128,160,192):
  for compact in (0,1):
    v=np.mean([max(cb2(host_lens(st,h),S,16,32,fixed,compact) for h in range(8)) for st in steps])
    print(f'S={S} K=16 seg=32 compact={compact}: {v:6.1f} s ({100*(v/base-1):+.1f}%)')
# lower bound: tokens/throughput ignoring tail
