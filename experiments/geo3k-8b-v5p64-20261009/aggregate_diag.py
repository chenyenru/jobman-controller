"""Collect the 4096-token diagnostic and compare with the 2048 step-0 baseline (controller side)."""
from control import *
import hashlib,time
from aggregate_loops import loop_signals
OUT=ROOT/'evaluation'/'diag4096';OUT.mkdir(parents=True,exist_ok=True);remote=ROOT/'evaluation'/'diag4096'
for i in range(8):
 r=ssh(i,f'ls {remote}');r.check_returncode()
 for name in r.stdout.split():
  if name.endswith('.jsonl') or name.endswith('.receipt.json'):scp_from(i,remote/name,OUT/name).check_returncode()
M=json.loads((ROOT/'protocol-diag4096.json').read_text());sel=M['selection']['indices']
rows={(r:=json.loads(l))['index']:r for f in sorted(OUT.glob('rank-*.jsonl')) for l in f.read_text().splitlines()}
assert sorted(rows)==sorted(sel),'missing or extra diagnostic rows'
base={(r:=json.loads(l))['index']:r for l in (ROOT/'evaluation/update-000000/generations.jsonl').read_text().splitlines()}
for i,r in rows.items():
 rep,ratio=loop_signals(r['output']);r['looping']=bool(r['truncated'] and (rep>=4 or ratio<0.2))
 b=base[i]['output'];k=min(len(b),len(r['output']),4000)
 r['prefix_matches_2048_run']=r['output'][:k]==b[:k]
 r['was_looping_at_2048']=base[i]['looping']
D=list(rows.values());fin=[r for r in D if not r['truncated']]
lens=sorted(r['generated_tokens'] for r in fin)
within=lambda n:sum(x<=n for x in lens)
base_fin_correct=sum(r['correct'] for r in base.values() if not r['truncated'])
summary=dict(manifest_sha256=hashlib.sha256((ROOT/'protocol-diag4096.json').read_bytes()).hexdigest(),items=len(D),max_new_tokens=4096,
 finished=len(fin),still_truncated=len(D)-len(fin),still_truncated_looping=sum(r['looping'] for r in D),
 correct=sum(r['correct'] for r in D),correct_among_newly_finished=sum(r['correct'] for r in fin),extraction_failures=sum(r['extraction_failed'] for r in D),
 by_2048_loop_label={lab:dict(n=sum(r['was_looping_at_2048']==v for r in D),finished=sum((not r['truncated']) and r['was_looping_at_2048']==v for r in D),correct=sum(r['correct'] for r in D if r['was_looping_at_2048']==v)) for lab,v in (('looping',True),('not_looping',False))},
 newly_finished_tokens=dict(p50=lens[len(lens)//2] if lens else None,p90=lens[int(.9*len(lens))] if lens else None,max=lens[-1] if lens else None,within_2560=within(2560),within_3072=within(3072),within_3584=within(3584)),
 full_set_projection=dict(correct_at_2048=sum(r['correct'] for r in base.values()),correct_at_4096=base_fin_correct+sum(r['correct'] for r in D),truncated_at_2048=len(D),truncated_at_4096=len(D)-len(fin),total=601),
 prefix_matches_2048_run=sum(r['prefix_matches_2048_run'] for r in D),
 generation_seconds_per_rank=[json.loads(f.read_text()).get('generation_seconds') for f in sorted(OUT.glob('rank-*.receipt.json'))],
 uploads=[(lambda d:d.get('uploaded') or d.get('upload_error'))(json.loads(f.read_text())) for f in sorted(OUT.glob('rank-*.receipt.json'))],observed_at=time.time())
(OUT/'summary.json').write_text(json.dumps(summary,indent=2))
(OUT/'generations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in sorted(D,key=lambda r:r['index'])))
print(json.dumps(summary,indent=2))
