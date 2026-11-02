"""Summarize audited paired outputs; bootstrap uncertainty uses paired resampling."""
import json,random,collections,math
from pathlib import Path
R=Path(__file__).parent

def compare():
 data=json.loads((R/'test.json').read_text());models={v:[json.loads(l) for l in (R/('qwen-'+v)/'generations.jsonl').read_text().splitlines()] for v in ['base','sft']}
 for v,rows in models.items():
  assert (R/('qwen-'+v)/'verified-summary.json').exists()
  assert [r['index'] for r in rows]==list(range(500))
 a=models['base'];b=models['sft'];diff=[int(y['correct'])-int(x['correct']) for x,y in zip(a,b)]
 rng=random.Random(42);draws=sorted(sum(rng.choices(diff,k=500))/500 for _ in range(10000))
 out={'base_correct':sum(x['correct'] for x in a),'sft_correct':sum(x['correct'] for x in b),'total':500,'sft_minus_base_accuracy':sum(diff)/500,'paired_bootstrap_95pct_ci':[draws[249],draws[9749]],'bootstrap_seed':42,'bootstrap_draws':10000,'base_wrong_sft_right':diff.count(1),'base_right_sft_wrong':diff.count(-1),'both_correct':sum(x['correct'] and y['correct'] for x,y in zip(a,b)),'subgroups':{}}
 groups=collections.defaultdict(list)
 for i,d in enumerate(data):
  groups['level/'+d['level']].append(i);groups['subject/'+d['subject']].append(i);groups['diagram-source/'+str('[asy]' in d['question'])].append(i)
 for key,ids in groups.items():out['subgroups'][key]={'total':len(ids),**{v:sum(models[v][i]['correct'] for i in ids) for v in models}}
 (R/'paired-comparison.json').write_text(json.dumps(out,indent=2)+'\n');return out
if __name__=='__main__':print(json.dumps(compare(),indent=2))
