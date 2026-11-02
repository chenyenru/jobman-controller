"""Per-module device time on TPU:0 (XLA Modules line), plus non-vision op breakdown."""
import gzip,json,sys,collections
with gzip.open(sys.argv[1],'rt') as f:d=json.load(f)
ev=d['traceEvents'] if isinstance(d,dict) else d
pids={e['pid']:e['args'].get('name','') for e in ev if e.get('ph')=='M' and e.get('name')=='process_name'}
tids={(e['pid'],e['tid']):e['args'].get('name','') for e in ev if e.get('ph')=='M' and e.get('name')=='thread_name'}
dev=[p for p,n in pids.items() if n.endswith('/device:TPU:0')]
mods=collections.Counter();mc=collections.Counter();ops=collections.Counter();oc=collections.Counter()
t0=min(e['ts'] for e in ev if e.get('ph')=='X' and e.get('pid') in dev);t1=max(e['ts']+e.get('dur',0) for e in ev if e.get('ph')=='X' and e.get('pid') in dev)
for e in ev:
    if e.get('ph')!='X' or e.get('pid') not in dev:continue
    ln=tids.get((e['pid'],e['tid']),'')
    if ln=='XLA Modules':mods[e['name']]+=e['dur'];mc[e['name']]+=1
    elif ln=='XLA Ops' and 'splash' not in e['name']:ops[e['name'].split('.')[0]]+=e['dur'];oc[e['name'].split('.')[0]]+=1
print(f'trace window on TPU:0 {(t1-t0)/1e6:.1f} s')
for n,v in mods.most_common(12):print(f'module {v/1e6:8.2f} s x{mc[n]:4d}  {n[:100]}')
T=sum(ops.values());print(f'non-splash ops total {T/1e6:.2f} s')
for n,v in ops.most_common(15):print(f'  op {v/1e6:8.3f} s x{oc[n]:7d}  {n[:80]}')
