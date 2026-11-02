import json,sys
from math_verify import parse,verify,LatexExtractionConfig,ExprExtractionConfig
def extract(text):return parse(text,extraction_config=[LatexExtractionConfig(),ExprExtractionConfig()],fallback_mode='no_fallback',extraction_mode='first_match')
for line in sys.stdin:
 try:
  x=json.loads(line)
  if x['op']=='parse':
   p=extract(x['text']);out={'value':str(p) if p else None}
  else:out={'value':bool(verify(extract(x['gold']),extract(x['pred'])))}
 except Exception as e:out={'error':repr(e)}
 print(json.dumps(out),flush=True)
