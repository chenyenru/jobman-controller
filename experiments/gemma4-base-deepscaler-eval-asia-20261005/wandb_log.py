"""Log the aggregate DeepScaleR scores of gemma4-base-deepscaler-eval-asia-20261005 to its controller W&B run; prints the run URL."""
import json,wandb
from pathlib import Path
P=Path(__file__).parent;E='gemma4-base-deepscaler-eval-asia-20261005'
s=json.loads((P/'summary.json').read_text());m=json.loads((P/'manifest.json').read_text())
run=wandb.init(entity='yec01764',project='gemma4-deepscaler-eval',id=E+'-summary',name=E+'-summary',resume='allow',allow_val_change=True,config=dict(manifest=m,manifest_sha256=m['manifest_sha256']))
log={}
for k,v in s['results'].items():
 for f in ['pass_at_1','problems_completed','samples_completed','correct_samples','truncated','extraction_failures','grading_timeouts']:
  if v.get(f) is not None:log[f'{k}/{f}']=v[f]
for k,v in s['results'].items():
 x=v.get('first_nonempty_box')
 if x:log[f'{k}/secondary_first_nonempty_box/pass_at_1']=x['pass_at_1'];log[f'{k}/secondary_first_nonempty_box/correct_samples']=x['correct_samples'];log[f'{k}/secondary_first_nonempty_box/no_answer']=x['no_answer']
run.log(log);run.summary.update(log);run.summary['secondary_metric_label']=s.get('secondary_metric',{}).get('label');run.finish();print(run.url)
