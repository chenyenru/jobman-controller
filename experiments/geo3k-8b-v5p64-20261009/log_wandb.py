"""Log the aggregated step-0 baseline to W&B from the controller (uses the controller's own W&B login)."""
from pathlib import Path
import json,sys
import wandb
R=Path('/home/rebecca/geo3k-8b-v5p64-20261009');OUT=R/'evaluation'/'update-000000'
P=json.loads((R/'protocol.json').read_text());S=json.loads((OUT/'summary.json').read_text())
rows=[json.loads(l) for l in (OUT/'generations.jsonl').read_text().splitlines()]
w=P['wandb']
run=wandb.init(entity=w['entity'],project=w['project'],id=w['run_id'],name=w['run_id'],resume='allow',job_type='baseline-eval',
 config=dict(protocol=P,manifest_sha256=S['manifest_sha256'],protocol_path=str(R/'protocol.json')))
run.log({'baseline/'+k:v for k,v in S.items() if isinstance(v,(int,float)) and not isinstance(v,bool)},step=0)
cols=['index','correct','format','truncated','looping','extraction_failed','generated_tokens','max_line_repeats','tail_compression_ratio','answer','ground_truth','output']
run.log({'baseline/generations':wandb.Table(columns=cols,data=[[r.get(c) for c in cols] for r in rows])},step=0)
for f in ('summary.json','generations.jsonl'):run.save(str(OUT/f),base_path=str(OUT),policy='now')
run.save(str(R/'protocol.json'),base_path=str(R),policy='now')
url=run.url;run.finish()
(R/'wandb-verified.json').write_text(json.dumps(dict(url=url,run_id=w['run_id'])))
print(url)
