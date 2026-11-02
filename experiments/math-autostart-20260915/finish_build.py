from pathlib import Path
import json,hashlib
A=Path(__file__).parent
for family in ['qwen','gemma']:
 d=A/family;j=json.loads((d/'job.json').read_text());p=json.loads((d/'reference-protocol.json').read_text());oldroot='/home/rebecca/math-transfer-20260915' if family=='qwen' else '/home/rebecca/gemma4-math-transfer-20260915'
 memold='/dev/shm/qwen35-sft934-hf-20260915' if family=='qwen' else '/home/rebecca/gemma4-math-memory-20260915'
 adapt=lambda s:s.replace(oldroot,j['root']).replace(memold,j['memory'])
 p.update(variant='sft',checkpoint_step=j['checkpoint']['step'],checkpoint=adapt(p['checkpoint']),resolved_cli_overrides=[adapt(s) for s in p['resolved_cli_overrides']],evaluator_sha256=j['evaluator_sha256'])
 p['checkpoint_hf_source']={**p['checkpoint_hf_source'],'repo':j['checkpoint']['repo'],'revision':j['checkpoint']['revision']}
 if family=='gemma':p['checkpoint_hf_source']['path']=j['memory']+'/hf'
 g=json.loads((A/'gemma/reference-protocol.json').read_text());p.update(runtime_versions=g['runtime_versions'],python_version='3.12.14',kv_cache_dtype='bfloat16',kvcache_source_sha256=g['kvcache_source_sha256'])
 p.pop('protocol_hash',None);p['protocol_hash']=hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':')).encode()).hexdigest();(d/'protocol.json').write_text(json.dumps(p,indent=2)+'\n')
