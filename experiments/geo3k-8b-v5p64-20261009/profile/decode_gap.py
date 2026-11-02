"""Decode-gap analysis of the fsdp4 batch-64 rollout trace (TPU:0): wall vs busy, gaps, op categories."""
import gzip,json,sys,collections,re,bisect
path=sys.argv[1]
with gzip.open(path,'rt') as f:d=json.load(f)
ev=d['traceEvents'] if isinstance(d,dict) else d
pids={e['pid']:e['args'].get('name','') for e in ev if e.get('ph')=='M' and e.get('name')=='process_name'}
tids={(e['pid'],e['tid']):e['args'].get('name','') for e in ev if e.get('ph')=='M' and e.get('name')=='thread_name'}
dev=[p for p,n in pids.items() if n.endswith('/device:TPU:0') or n.endswith('TPU:0')]
print('TPU:0 pids',[(p,pids[p]) for p in dev])
print('lines',sorted({tids[k] for k in tids if k[0] in dev}))
X=[e for e in ev if e.get('ph')=='X' and e.get('pid') in dev]
mods=[e for e in X if 'Modules' in tids.get((e['pid'],e['tid']),'')]
ops=sorted([e for e in X if tids.get((e['pid'],e['tid']),'')=='XLA Ops'],key=lambda e:e['ts'])
print('modules on TPU:0 (top by duration):')
for m in sorted(mods,key=lambda e:-e['dur'])[:8]:print(f"  {m['dur']/1e3:9.1f} ms  {m['name'][:100]}")
dec=max((m for m in mods if 'decode' in m['name'].lower()),key=lambda e:e['dur'],default=None) or max(mods,key=lambda e:e['dur'])
t0,t1=dec['ts'],dec['ts']+dec['dur']
inside=[o for o in ops if o['ts']>=t0 and o['ts']+o['dur']<=t1+1]
busy=sum(o['dur'] for o in inside)
# union of op intervals (ops can overlap on one line rarely)
u=0;cur_s=cur_e=None
for o in inside:
    s,e_=o['ts'],o['ts']+o['dur']
    if cur_e is None or s>cur_e:
        if cur_e is not None:u+=cur_e-cur_s
        cur_s,cur_e=s,e_
    else:cur_e=max(cur_e,e_)
if cur_e is not None:u+=cur_e-cur_s
print(f"\nDECODE module: {dec['name'][:90]}\n  wall {dec['dur']/1e3:.1f} ms, ops {len(inside)}, busy(sum) {busy/1e3:.1f} ms, busy(union) {u/1e3:.1f} ms, idle {100*(1-u/dec['dur']):.1f}%")
gaps=[inside[i+1]['ts']-(inside[i]['ts']+inside[i]['dur']) for i in range(len(inside)-1)]
gaps=[g for g in gaps if g>0]
gs=sorted(gaps)
if gs:
    tot=sum(gs);print(f"  gaps: n={len(gs)} total {tot/1e3:.1f} ms, median {gs[len(gs)//2]:.1f} us, p99 {gs[int(.99*len(gs))]:.0f} us, max {gs[-1]/1e3:.2f} ms; gaps>100us: {sum(g for g in gs if g>100)/1e3:.1f} ms in {sum(1 for g in gs if g>100)}")
def cat(n):
    n=n.lower()
    for k in ('all-gather','reduce-scatter','all-reduce','all-to-all','collective-permute','dynamic-update-slice','while','conditional','copy','convolution','dot','custom-call','fusion','send','recv'):
        if k in n:return k
    return 'other'
c=collections.Counter();cc=collections.Counter();byname=collections.Counter();bycnt=collections.Counter()
for o in inside:
    k=cat(o['name']);c[k]+=o['dur'];cc[k]+=1;byname[re.sub(r'[.\d]+$','',o['name'])]+=o['dur'];bycnt[re.sub(r'[.\d]+$','',o['name'])]+=1
print('  op time by category (ms):')
for k,v in c.most_common():print(f"    {k:22s} {v/1e3:9.1f}  x{cc[k]}")
print('  top op names:')
for k,v in byname.most_common(15):print(f"    {v/1e3:9.1f} ms x{bycnt[k]:6d}  {k[:100]}")
# per-iteration estimate: find a per-step marker op (most frequent name with count near number of steps)
steps=collections.Counter(re.sub(r'[.\d]+$','',o['name']) for o in inside)
print('  most frequent ops:',[(k[:40],v) for k,v in steps.most_common(6)])
# event args on a long gap: what precedes the biggest gaps
big=sorted(range(len(inside)-1),key=lambda i:-(inside[i+1]['ts']-(inside[i]['ts']+inside[i]['dur'])))[:8]
print('  biggest gaps (preceding op -> next op):')
for i in big:
    g=inside[i+1]['ts']-(inside[i]['ts']+inside[i]['dur'])
    print(f"    {g/1e3:7.2f} ms  {inside[i]['name'][:45]} -> {inside[i+1]['name'][:45]}")
# what else runs on TPU:0 lines during decode (e.g. host-device transfers, steps)
other=collections.Counter()
for e in X:
    ln=tids.get((e['pid'],e['tid']),'')
    if ln not in ('XLA Ops',) and 'Modules' not in ln and e['ts']>=t0 and e['ts']<=t1:other[ln]+=e['dur']
print('  other TPU:0 lines during decode (ms):',{k:round(v/1e3,1) for k,v in other.most_common(8)})
