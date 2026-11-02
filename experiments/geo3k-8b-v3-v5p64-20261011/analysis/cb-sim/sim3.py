import json,sys,numpy as np
exec(open('sim.py').read().split('steps=sorted')[0])
MEAS={16:7.17,32:8.86,64:13.5,96:18.18,128:22.98,160:27.5,192:32.19}
def sm(B):
    ks=sorted(MEAS)
    if B in MEAS:return MEAS[B]
    return float(np.interp(B,ks,[MEAS[k] for k in ks]))
globals()['sm']=sm
def step_ms(B):return sm(B)
globals()['step_ms']=step_ms
steps=sorted({r[0] for r in D});fixed=0.5
bp=[max(pairs(host_lens(st,h)) for h in range(8)) for st in steps];base=np.mean(bp);print('pairs (measured 13.5 ms) slowest host',round(base,1))
for S in (64,96,128,160,192):
  for mn in (16,32,64):
    if mn>S:continue
    def cbm(lens,S=S,mn=mn):
        q=list(lens);t=0.0;rem=np.full(S,-1);cur=S;K=16;seg=32
        n=min(S,len(q));t+=prefill_s(K,fixed)*int(np.ceil(n/K));rem[:n]=q[:n];q=q[n:]
        while (rem>0).any() or q:
            t+=seg*sm(cur)/1000
            rem=np.where(rem>0,rem-seg,rem);rem=np.where((rem<=0)&(rem!=-1),-1,rem)
            free=np.flatnonzero(rem==-1)
            while q and len(free)>=min(K,len(q)):
                k=min(K,len(q));t+=prefill_s(K,fixed)+0.05;rem[free[:k]]=q[:k];q=q[k:];free=free[k:]
            if not q:
                live=rem[rem>0]
                while cur//2>=mn and len(live)<=cur//2:cur//=2;t+=0.1
                rem=np.concatenate([live,np.full(cur-len(live),-1)])
        return t
    v=np.mean([max(cbm(host_lens(st,h)) for h in range(8)) for st in steps])
    print(f'S={S} min={mn}: {v:6.1f} s ({100*(v/base-1):+.1f}%)')
