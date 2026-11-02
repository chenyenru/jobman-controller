"""Log the 4096-token diagnostic to W&B from the controller (controller's own W&B login)."""
from pathlib import Path
import json,wandb
R=Path('/home/rebecca/geo3k-8b-v5p64-20261009');OUT=R/'evaluation'/'diag4096'
P=json.loads((R/'protocol-diag4096.json').read_text());S=json.loads((OUT/'summary.json').read_text())
rows=[json.loads(l) for l in (OUT/'generations.jsonl').read_text().splitlines()]
w=P['wandb'];run=wandb.init(entity=w['entity'],project=w['project'],id=w['run_id'],name=w['run_id'],resume='allow',job_type='diagnostic',config=dict(protocol=P,manifest_sha256=S['manifest_sha256']))
flat={'diag4096/'+k:v for k,v in S.items() if isinstance(v,(int,float)) and not isinstance(v,bool)}
flat.update({f'diag4096/projection/{k}':v for k,v in S['full_set_projection'].items()});flat.update({f'diag4096/newly_finished_tokens/{k}':v for k,v in S['newly_finished_tokens'].items() if v is not None})
run.log(flat,step=0)
cols=['index','correct','truncated','looping','was_looping_at_2048','extraction_failed','generated_tokens','answer','ground_truth','output']
run.log({'diag4096/generations':wandb.Table(columns=cols,data=[[r.get(c) for c in cols] for r in rows])},step=0)
for f in ('summary.json','generations.jsonl'):run.save(str(OUT/f),base_path=str(OUT),policy='now')
run.save(str(R/'protocol-diag4096.json'),base_path=str(R),policy='now')
url=run.url;run.finish();(R/'wandb-diag4096.json').write_text(json.dumps(dict(url=url)));print(url)
