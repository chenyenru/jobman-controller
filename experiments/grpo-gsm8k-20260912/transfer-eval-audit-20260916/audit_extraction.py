"""Diagnostic only: do not replace official outputs or scores."""
import json
from pathlib import Path
from math_verify import parse,verify,LatexExtractionConfig,ExprExtractionConfig
root=Path('/home/rebecca/vllm-eval-reruns-20260916')
phrase='Please reason step by step, and put your final answer within \\boxed{}.'
def extract(t):return parse(t,extraction_config=[LatexExtractionConfig(),ExprExtractionConfig()],fallback_mode='no_fallback',extraction_mode='first_match')
report={'purpose':'Sensitivity to removing exact echoed instruction; not replacement scores or recommended protocol','cases':{}}
for key in ['gemma-base-math','gemma-sft-math']:
 rows=json.loads((root/key/'generations.json').read_text());changes=[];examined=0
 for r in rows:
  if phrase not in r['generated_text'] or not r['extraction_failed']:continue
  examined+=1;pred=extract(r['generated_text'].replace(phrase,''))
  if pred:
   changes.append({'index':r['index'],'recovered_prediction':str(pred),'correct_under_diagnostic':bool(verify(extract(r['reference']),pred))})
 report['cases'][key]={'examined':examined,'recovered_extractions':len(changes),'recovered_correct':sum(c['correct_under_diagnostic'] for c in changes),'changes':changes}
(Path(__file__).parent/'extraction-sensitivity.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:{a:b for a,b in v.items() if a!='changes'} for k,v in report['cases'].items()}))
