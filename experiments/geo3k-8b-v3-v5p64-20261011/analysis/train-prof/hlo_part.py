import json,sys,collections,re
from xprof.convert import raw_to_tool_data as r
data,_=r.xspace_to_tool_data([sys.argv[1]],'hlo_stats',{})
tab=json.loads(data);tab=tab[0] if isinstance(tab,list) else tab
cols=[c['label'] for c in tab['cols']];I={c:i for i,c in enumerate(cols)}
rows=[[c.get('v') if isinstance(c,dict) else c for c in row['c']] for row in tab['rows']]
print('columns:',cols)
json.dump(dict(cols=cols,rows=rows),open('hlo_stats_update3.json','w'))
for prog in sorted(set(str(x[I['Program id']]) for x in rows)):
    rs=[x for x in rows if str(x[I['Program id']])==prog]
    cat=collections.Counter()
    for x in rs:cat[x[I['HLO op category']]]+=float(x[I['Total self time (us)']])
    tot=sum(cat.values())
    if tot<1e5:continue
    name=rs[0][I['HLO op name']] if 'Program name' not in I else rs[0][I['Program name']]
    print(f'== program {prog} total {tot/1e6:.2f} s')
    for k,v in cat.most_common(14):print(f'   {v/1e6:7.3f} s {100*v/tot:5.1f}%  {k}')
    for x in sorted(rs,key=lambda x:-float(x[I['Total self time (us)']]))[:12]:
        txt=re.sub(r'\s+',' ',str(x[I['HLO op text']]))[:170]
        print(f"     {float(x[I['Total self time (us)']])/1e6:7.3f} s x{x[I['#Occurrences']]} {str(x[I['HLO op category']])[:20]:20s} {txt}")
