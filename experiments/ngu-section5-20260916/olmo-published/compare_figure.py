import json
from pathlib import Path
import pyarrow.parquet as pq
import pymupdf
r=Path(__file__).resolve().parent
rows=sum([pq.read_table(r/f'test_{y}-00000-of-00001.parquet').to_pylist() for y in [2024,2025]],[])
p=pymupdf.open('/tmp/ngu-paper.pdf')[1]
bars=[d['rect'] for d in p.get_drawings() if d['fill'] and abs(d['fill'][0]-.548974)<.001 and d['rect'].x0<230 and d['rect'].y1<170]
scale=166.16201782226562-91.55873107910156
out={'grouping_note':'Inferred count thresholds that reproduce Figure 1 baseline bars; not verified from plotting source. Combines both years.','groups':{}}
for name,selected,b in zip(['hard','medium','easy'],[[x for x in rows if x['pass_count']==0],[x for x in rows if 0<x['pass_count']<=5],[x for x in rows if x['pass_count']>5]],bars):
 c=sum(x['pass_count'] for x in selected);n=sum(x['num_samples'] for x in selected)
 out['groups'][name]={'questions':len(selected),'published_correct':c,'responses':n,'published_pass_at_1':c/n,'figure_baseline_from_vector_geometry':b.height/scale}
(r/'figure1-comparison.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
