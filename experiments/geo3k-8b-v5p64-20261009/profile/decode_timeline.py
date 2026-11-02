"""Timeline around the decode module: TPU:0 modules in order, and host activity in the gaps."""
import gzip,json,sys,collections
with gzip.open(sys.argv[1],'rt') as f:d=json.load(f)
ev=d['traceEvents'] if isinstance(d,dict) else d
pids={e['pid']:e['args'].get('name','') for e in ev if e.get('ph')=='M' and e.get('name')=='process_name'}
tids={(e['pid'],e['tid']):e['args'].get('name','') for e in ev if e.get('ph')=='M' and e.get('name')=='thread_name'}
print('processes:',sorted(set(pids.values()))[:20])
X=[e for e in ev if e.get('ph')=='X']
tpu0=[p for p,n in pids.items() if n.endswith('TPU:0')][0]
mods=sorted([e for e in X if e['pid']==tpu0 and 'Modules' in tids.get((e['pid'],e['tid']),'')],key=lambda e:e['ts'])
T0=mods[0]['ts']
pre=next(m for m in mods if 'prefill' in m['name']);dec=next(m for m in mods if 'decode' in m['name'])
print(f"trace span {(max(e['ts']+e.get('dur',0) for e in X)-min(e['ts'] for e in X))/1e6:.1f} s")
print('TPU:0 modules (t from first module, s):')
for m in mods:
    if m['dur']>500 or m is pre or m is dec:print(f"  t={(m['ts']-T0)/1e6:8.3f}  dur {m['dur']/1e3:9.1f} ms  {m['name'][:70]}")
# all TPU devices: decode module per device
for p,n in pids.items():
    if 'TPU:' in n:
        ms=[e for e in X if e['pid']==p and 'decode' in e['name'] and 'Modules' in tids.get((e['pid'],e['tid']),'')]
        if ms:print(f"  {n[-12:]} decode modules: {[(round((m['ts']-T0)/1e6,3),round(m['dur']/1e3,1)) for m in ms]}")
a,b=pre['ts']+pre['dur'],dec['ts']+dec['dur']
print(f"\nprefill end t={(a-T0)/1e6:.3f}s, decode start t={(dec['ts']-T0)/1e6:.3f}s (gap {(dec['ts']-a)/1e3:.1f} ms), decode end t={(b-T0)/1e6:.3f}s")
last=max(e['ts']+e.get('dur',0) for e in X)
print(f"after decode end until trace end: {(last-b)/1e6:.2f} s")
host=[p for p,n in pids.items() if 'TPU' not in n]
win=collections.Counter();cnt=collections.Counter()
for e in X:
    if e['pid'] in host and e['ts']>=a-1 and e['ts']<=last:
        win[(pids[e['pid']][-25:],tids.get((e['pid'],e['tid']),'')[-25:],e['name'][:60])]+=e['dur'];cnt[(pids[e['pid']][-25:],tids.get((e['pid'],e['tid']),'')[-25:],e['name'][:60])]+=1
print('host events after prefill end (top by total ms):')
for k,v in win.most_common(25):print(f"  {v/1e3:10.1f} ms x{cnt[k]:6d}  {k}")
