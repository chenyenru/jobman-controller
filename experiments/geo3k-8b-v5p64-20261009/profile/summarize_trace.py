"""Summarize a Chrome-format xprof trace: device time per op name on TPU:0, top N."""
import gzip,json,sys,collections
path=sys.argv[1]
with gzip.open(path,'rt') as f:d=json.load(f)
ev=d['traceEvents'] if isinstance(d,dict) else d
pids={e['pid']:e['args'].get('name','') for e in ev if e.get('ph')=='M' and e.get('name')=='process_name'}
tids={(e['pid'],e['tid']):e['args'].get('name','') for e in ev if e.get('ph')=='M' and e.get('name')=='thread_name'}
dev=[p for p,n in pids.items() if '/device:TPU:0' in n and 'TPU:0' in n]
print('device pids',[(p,pids[p]) for p in dev][:3])
lines=collections.Counter(tids[k] for k in tids if k[0] in dev)
print('lines on TPU:0',list(lines)[:12])
tot=collections.Counter();cnt=collections.Counter();per_line=collections.Counter()
for e in ev:
    if e.get('ph')=='X' and e.get('pid') in dev:
        ln=tids.get((e['pid'],e['tid']),'')
        per_line[ln]+=e.get('dur',0)
        if 'XLA Ops' in ln or ln=='XLA Ops':tot[e['name']]+=e.get('dur',0);cnt[e['name']]+=1
print('time per line (ms):',{k:round(v/1000,1) for k,v in per_line.most_common(8)})
T=sum(tot.values())
print(f'XLA Ops total {T/1000:.1f} ms')
for n,v in tot.most_common(int(sys.argv[2]) if len(sys.argv)>2 else 30):print(f'{v/1000:10.1f} ms {100*v/max(T,1):5.1f}% x{cnt[n]:7d}  {n[:110]}')
