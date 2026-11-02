"""Summarize a training-update trace: TPU:0 module timeline (busy vs idle), per-program time,
HLO category split (compute vs collectives), host activity during device idle gaps.

usage: analyze_train.py <trace.json.gz> <xplane.pb>
"""
import gzip,json,sys,collections,re
with gzip.open(sys.argv[1],'rt') as f:d=json.load(f)
ev=d['traceEvents'] if isinstance(d,dict) else d
pids={e['pid']:e['args'].get('name','') for e in ev if e.get('ph')=='M' and e.get('name')=='process_name'}
tids={(e['pid'],e['tid']):e['args'].get('name','') for e in ev if e.get('ph')=='M' and e.get('name')=='thread_name'}
X=[e for e in ev if e.get('ph')=='X']
tpu0=[p for p,n in pids.items() if n.endswith('TPU:0')][0]
mods=sorted([e for e in X if e['pid']==tpu0 and 'Modules' in tids.get((e['pid'],e['tid']),'')],key=lambda e:e['ts'])
span0=min(e['ts'] for e in X);span1=max(e['ts']+e.get('dur',0) for e in X)
T0,T1=mods[0]['ts'],mods[-1]['ts']+mods[-1]['dur']
busy=0;end=-1;gaps=[]
for m in mods:
    s,e=m['ts'],m['ts']+m['dur']
    if end>=0 and s>end:gaps.append((end,s))
    busy+=max(0,e-max(s,end));end=max(end,e)
win=T1-T0
print(f'trace span {(span1-span0)/1e6:.1f} s; TPU:0 module window {win/1e6:.1f} s; busy {busy/1e6:.1f} s ({100*busy/win:.1f}%); idle {(win-busy)/1e6:.1f} s in {len(gaps)} gaps')
gd=sorted((b-a for a,b in gaps),reverse=True)
for lo,hi in ((0,1e3),(1e3,1e4),(1e4,1e5),(1e5,1e6),(1e6,1e12)):
    sel=[g for g in gd if lo<=g<hi];print(f'  gaps {lo/1e3:>7.0f}-{hi/1e3:<9.0f}ms: n={len(sel):5d} total {sum(sel)/1e6:7.2f} s')
prog=collections.Counter();pn=collections.Counter()
for m in mods:k=re.sub(r'\(\d+\)$','',m['name'])[:80];prog[k]+=m['dur'];pn[k]+=1
print('TPU:0 programs by total time:')
for k,v in prog.most_common(15):print(f'  {v/1e6:8.2f} s  x{pn[k]:5d}  mean {v/pn[k]/1e3:9.1f} ms  {k}')
# host activity during the 20 largest gaps
host=[p for p,n in pids.items() if 'TPU' not in n]
big=sorted(gaps,key=lambda g:g[0]-g[1])[:200]
hw=collections.Counter();hc=collections.Counter()
for e in X:
    if e['pid'] not in host:continue
    s,t=e['ts'],e['ts']+e.get('dur',0)
    for a,b in big:
        ov=min(t,b)-max(s,a)
        if ov>0:
            k=(tids.get((e['pid'],e['tid']),'')[-28:],e['name'][:70]);hw[k]+=ov;hc[k]+=1
print(f'host events overlapping the {len(big)} largest idle gaps (total {sum(b-a for a,b in big)/1e6:.2f} s):')
for k,v in hw.most_common(25):print(f'  {v/1e6:8.3f} s x{hc[k]:6d}  {k}')
# HLO stats
from xprof.convert import raw_to_tool_data as r
data,_=r.xspace_to_tool_data([sys.argv[2]],'hlo_stats',{})
tab=json.loads(data);tab=tab[0] if isinstance(tab,list) else tab
cols=[c['label'] for c in tab['cols']];I={c:i for i,c in enumerate(cols)}
rows=[[c.get('v') if isinstance(c,dict) else c for c in row['c']] for row in tab['rows']]
print('columns:',cols)
cat=collections.Counter();fl=collections.Counter();by=collections.Counter()
for x in rows:
    c=x[I['HLO op category']];cat[c]+=float(x[I['Total self time (us)']])
tot=sum(cat.values())
print(f'HLO self time total {tot/1e6:.2f} s (all programs, TPU:0)')
for k,v in cat.most_common(20):print(f'  {v/1e6:8.2f} s {100*v/tot:5.1f}%  {k}')
fk=[c for c in cols if 'FLOP' in c.upper() or 'flop' in c]
print('flop columns:',fk)
top=sorted(rows,key=lambda x:-float(x[I['Total self time (us)']]))[:30]
print('top 30 HLO ops:')
for x in top:
    txt=re.sub(r'\s+',' ',str(x[I['HLO op text']]))[:150]
    print(f"  {float(x[I['Total self time (us)']])/1e6:7.3f} s x{x[I['#Occurrences']]:6} {str(x[I['HLO op category']])[:22]:22s} {str(x[I['HLO op name']])[:40]:40s} {txt}")

