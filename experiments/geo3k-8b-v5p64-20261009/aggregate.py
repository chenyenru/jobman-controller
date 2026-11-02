"""Collect the eight per-rank baseline files and summarize (controller side, no TPU work)."""
from control import *
import collections,hashlib,re,time,zlib
OUT=ROOT/'evaluation'/'update-000000';OUT.mkdir(parents=True,exist_ok=True)
remote=ROOT/'evaluation'/'update-000000'
receipts=[]
for i in range(8):
 r=ssh(i,f'ls {remote}');r.check_returncode()
 for name in r.stdout.split():
  if name.endswith('.jsonl') or name.endswith('.receipt.json'):
   scp_from(i,remote/name,OUT/name).check_returncode()
rows=[json.loads(l) for f in sorted(OUT.glob('rank-*.jsonl')) for l in f.read_text().splitlines()]
receipts=[json.loads(f.read_text()) for f in sorted(OUT.glob('rank-*.receipt.json'))]
assert sorted(r['index'] for r in rows)==list(range(601)),'missing or duplicate examples'
manifest=hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()
assert all(r['manifest_sha256']==manifest for r in rows)

def loop_signals(text):
 lines=[re.sub(r'\s+',' ',l).strip() for l in re.split(r'[\n.]',text)]
 lines=[l for l in lines if len(l)>=25]
 top=collections.Counter(lines).most_common(1)
 tail=text[-4000:].encode()
 ratio=len(zlib.compress(tail))/max(1,len(tail))
 return (top[0][1] if top else 0),ratio
for r in rows:
 rep,ratio=loop_signals(r['output'])
 r['max_line_repeats']=rep;r['tail_compression_ratio']=round(ratio,3)
 r['looping']=bool(r['truncated'] and (rep>=4 or ratio<0.2))
n=len(rows);trunc=[r for r in rows if r['truncated']];fin=[r for r in rows if not r['truncated']]
q=lambda xs,p:sorted(xs)[min(len(xs)-1,int(p*len(xs)))] if xs else None
fin_len=[r['generated_tokens'] for r in fin]
summary=dict(experiment_id=EXPERIMENT,manifest_sha256=manifest,checkpoint=json.loads((ROOT/'protocol.json').read_text())['model'],shots=0,max_new_tokens=2048,decoding='greedy',
 correct=sum(r['correct'] for r in rows),total=n,accuracy=sum(r['correct'] for r in rows)/n,format_accuracy=sum(r['format'] for r in rows)/n,
 truncated=len(trunc),truncation_rate=len(trunc)/n,extraction_failures=sum(r['extraction_failed'] for r in rows),
 truncated_looping=sum(r['looping'] for r in trunc),truncated_not_looping=sum(not r['looping'] for r in trunc),
 correct_among_finished=sum(r['correct'] for r in fin),finished=len(fin),
 finished_tokens=dict(mean=(sum(fin_len)/len(fin_len) if fin_len else None),p50=q(fin_len,.5),p90=q(fin_len,.9),p99=q(fin_len,.99),max=max(fin_len) if fin_len else None),
 finished_over_1536_tokens=sum(x>1536 for x in fin_len),
 generation_seconds_per_rank=[rc.get('generation_seconds') for rc in receipts],uploads=[rc.get('uploaded') or rc.get('upload_error') for rc in receipts],
 loop_rule='truncated and (a >=25-char line/sentence repeated >=4 times, or zlib ratio of last 4000 chars < 0.2)',observed_at=time.time())
(OUT/'summary.json').write_text(json.dumps(summary,indent=2))
(OUT/'generations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in sorted(rows,key=lambda r:r['index'])))
print(json.dumps(summary,indent=2))
