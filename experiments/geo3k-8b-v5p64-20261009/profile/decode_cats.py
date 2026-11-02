import json,sys,collections,re
from xprof.convert import raw_to_tool_data as r
data,_=r.xspace_to_tool_data([sys.argv[1]],'hlo_stats',{})
tab=json.loads(data);tab=tab[0] if isinstance(tab,list) else tab
cols=[c['label'] for c in tab['cols']];I={c:i for i,c in enumerate(cols)}
rows=[[c.get('v') if isinstance(c,dict) else c for c in row['c']] for row in tab['rows']]
dec=[x for x in rows if str(x[I['Program id']])=='2247600576558876181']
STEPS=2496
def shape_sig(text):
    m=re.match(r'%\S+ = (\S+?)\{',text or '');out=m.group(1) if m else '?'
    ins=re.findall(r'(bf16|f32|s32|pred|u32)\[([\d,]*)\]',(text or '')[len(m.group(0)) if m else 0:])
    return out,ins[:3]
for catname in ('loop fusion','slice','all-reduce','convolution fusion'):
    rs=[x for x in dec if x[I['HLO op category']]==catname]
    g=collections.Counter();n=collections.Counter()
    for x in rs:
        out,ins=shape_sig(x[I['HLO op text']])
        key=(out,tuple(f'{a}[{b}]' for a,b in ins))
        g[key]+=float(x[I['Total self time (us)']]);n[key]+=int(x[I['#Occurrences']])
    tot=sum(g.values())
    print(f'== {catname}: {tot/1e3:.0f} ms total = {tot/STEPS/1e3:.2f} ms/step, {sum(n.values())/STEPS:.0f} ops/step')
    for k,v in g.most_common(8):print(f'   {v/STEPS/1e3:6.3f} ms/step {n[k]/STEPS:7.1f}/step  out {k[0][:34]:34s} in {" ".join(k[1])[:90]}')
