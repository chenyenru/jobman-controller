import gzip,json,sys,collections
with gzip.open(sys.argv[1],'rt') as f:d=json.load(f)
ev=d['traceEvents'] if isinstance(d,dict) else d
pids={e['pid']:e['args'].get('name','') for e in ev if e.get('ph')=='M' and e.get('name')=='process_name'}
tids={(e['pid'],e['tid']):e['args'].get('name','') for e in ev if e.get('ph')=='M' and e.get('name')=='thread_name'}
X=[e for e in ev if e.get('ph')=='X']
tpu0=[p for p,n in pids.items() if n.endswith('TPU:0')][0]
mods=sorted([e for e in X if e['pid']==tpu0 and 'Modules' in tids.get((e['pid'],e['tid']),'')],key=lambda e:e['ts'])
T0=mods[0]['ts'];dec=next(m for m in mods if 'decode' in m['name']);end=dec['ts']+dec['dur']
print('device events (any TPU pid, any line) starting after decode end, by line:')
c=collections.Counter();first={}
for e in X:
    if 'TPU' in pids[e['pid']] and e['ts']>=end:
        k=(pids[e['pid']][-6:],tids.get((e['pid'],e['tid']),''),e['name'][:50]);c[k]+=e['dur'];first.setdefault(k,(e['ts']-T0)/1e6)
for k,v in c.most_common(15):print(f"  {v/1e3:9.1f} ms first t={first[k]:.2f}s {k}")
print('host events overlapping [decode end, +14s], by thread/name (excluding long waits):')
h=collections.Counter();hn=collections.Counter()
for e in X:
    if pids[e['pid']]=='/host:CPU' and e['ts']+e.get('dur',0)>=end and e['ts']<=end+14.5e6 and e.get('dur',0)<5e6:
        k=(tids.get((e['pid'],e['tid']),'')[-30:],e['name'][:70]);h[k]+=e['dur'];hn[k]+=1
for k,v in h.most_common(25):print(f"  {v/1e3:9.1f} ms x{hn[k]:5d} {k}")
print('long host events (>1 s) overlapping the tail:')
for e in sorted([e for e in X if pids[e['pid']]=='/host:CPU' and e.get('dur',0)>1e6 and e['ts']+e['dur']>=end],key=lambda e:e['ts']):
    print(f"  t={(e['ts']-T0)/1e6:7.2f}..{(e['ts']+e['dur']-T0)/1e6:7.2f}s {tids.get((e['pid'],e['tid']),'')[-20:]} {e['name'][:80]}")
