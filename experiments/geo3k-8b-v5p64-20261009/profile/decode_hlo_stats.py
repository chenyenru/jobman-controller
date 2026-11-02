"""Per-HLO-op stats for jit__decode_fn from the raw xplane (xprof hlo_stats tool), grouped by category."""
import json,sys,collections,re
from xprof.convert import raw_to_tool_data as r
path=sys.argv[1]
data,_=r.xspace_to_tool_data([path],'hlo_stats',{})
d=json.loads(data) if isinstance(data,(str,bytes)) else data
tab=d[0] if isinstance(d,list) else d
cols=[c['label'] if isinstance(c,dict) else c for c in tab['cols']]
print('cols',cols)
rows=[[c.get('v') if isinstance(c,dict) else c for c in row['c']] for row in tab['rows']]
idx={c:i for i,c in enumerate(cols)}
def col(*names):
    for n in names:
        for c in cols:
            if c.lower()==n.lower():return idx[c]
    for n in names:
        for c in cols:
            if n.lower() in c.lower():return idx[c]
pcol=col('Program id','Program');ccol=col('HLO op category','Category');ncol=col('HLO op name','Op name');ecol=col('Total self time (us)','self time');occ=col('#Occurrences','Occurrences');bw=col('Measured memory BW (GiB/s)','memory BW');textcol=col('HLO op text','text')
print('using',[cols[i] if i is not None else None for i in (pcol,ccol,ncol,ecol,occ,bw)])
dec=[x for x in rows if str(x[pcol])=='2247600576558876181']
print('decode rows',len(dec),'of',len(rows))
tot=sum(float(x[ecol] or 0) for x in dec)
print(f'decode total self time {tot/1e3:.1f} ms')
cat=collections.Counter();cnt=collections.Counter()
for x in dec:cat[x[ccol]]+=float(x[ecol] or 0);cnt[x[ccol]]+=int(x[occ] or 0)
for k,v in cat.most_common():print(f'  {str(k)[:28]:28s} {v/1e3:9.1f} ms {100*v/tot:5.1f}%  occ {cnt[k]}')
bound=collections.Counter()
bcol=col('Bound by')
for x in dec:bound[x[bcol]]+=float(x[ecol] or 0)
print('bound by:',{k:round(v/1e3,1) for k,v in bound.most_common()})
print('top decode ops:')
for x in sorted(dec,key=lambda x:-float(x[ecol] or 0))[:22]:
    t=str(x[textcol])[:110] if textcol is not None else ''
    print(f"  {float(x[ecol])/1e3:8.1f} ms x{x[occ]:>7} {str(x[ccol])[:16]:16s} bw {x[bw] if bw is not None else ''} {str(x[ncol])[:28]} | {t}")
