"""Correlate stall windows (micro-steps >1.2 s, from bench STALL lines) with per-host sampler deltas."""
import json,re,glob,statistics as st
rows=[json.loads(l[6:]) for l in open('bench-train-1.log',errors='ignore') if l.startswith('STALL ')]
win=[(r['t0'],r['t0']+r['sec'],r['sec']>1.2) for r in rows]
t_lo,t_hi=win[0][0],win[-1][1]
print(f'{len(rows)} micro-steps, {sum(w[2] for w in win)} slow; window {t_hi-t_lo:.0f} s')
def parse(f):
    out=[]
    for line in open(f,errors='ignore'):
        p=line.split();
        if not p:continue
        d={'t':float(p[0])}
        for kv in p[1:]:
            if '=' in kv:
                k,v=kv.split('=',1)
                try:d[k]=float(v)
                except ValueError:d[k]=v
        m=re.search(r'states=(\S*)',line);d['D']=0
        if m:
            for kv in m.group(1).split(','):
                if kv.startswith('D:'):d['D']=int(kv[2:])
        out.append(d)
    return out
keys=['memory_some','memory_full','io_some','cpu_some','compact_stall','allocstall_movable','pgscan_direct','pgmajfault','pgfault']
for f in sorted(glob.glob('sampler-*.log')):
    S=[d for d in parse(f) if t_lo-1<=d['t']<=t_hi+1]
    if len(S)<10:print(f,'too few samples',len(S));continue
    acc={True:{k:0.0 for k in keys},False:{k:0.0 for k in keys}};dur={True:0.0,False:0.0};Dmax={True:0,False:0}
    for a,b in zip(S,S[1:]):
        mid=(a['t']+b['t'])/2;slow=any(w0<=mid<w1 and s for w0,w1,s in win)
        dt=b['t']-a['t'];dur[slow]+=dt;Dmax[slow]=max(Dmax[slow],b['D'])
        for k in keys:
            if k in a and k in b:acc[slow][k]+=b[k]-a[k]
    rate=lambda s,k:acc[s][k]/max(dur[s],1e-9)
    print(f"{f}: stall {dur[True]:.0f}s vs normal {dur[False]:.0f}s | " + ' '.join(f"{k} {rate(True,k):.0f}/{rate(False,k):.0f}" for k in keys) + f" | D-threads max {Dmax[True]}/{Dmax[False]}")
