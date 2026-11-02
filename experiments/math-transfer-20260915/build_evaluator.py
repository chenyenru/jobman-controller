from pathlib import Path
R=Path(__file__).parent
s=Path('/home/rebecca/gsm8k-zero-shot-matched-20260915/eval_qwen.py').read_text()
s=s.replace('gsm8k-zero-shot-matched-20260915','math-transfer-20260915').replace('1319','500').replace('1024','2048').replace('1280','3072').replace('256','1024')
# Correct SHA256 names after numeric replacements.
s=s.replace('sha1024','sha256').replace('hashlib.sha1024','hashlib.sha256')
a=s.index('def number(');b=s.index('\ndef prepare',a)
s=s[:a]+'''def number(text):
 from math_verify import parse, LatexExtractionConfig, ExprExtractionConfig
 return parse(text,extraction_config=[LatexExtractionConfig(),ExprExtractionConfig()],fallback_mode='no_fallback',extraction_mode='first_match')
def equivalent(pred,target):
 from math_verify import verify
 return bool(pred) and bool(verify(target,pred))
'''+s[b:]
s=s.replace("r['question']}]", "r['question']+'\\nPlease reason step by step, and put your final answer within \\\\boxed{}.'}]")
s=s.replace("'gsm8k-zero-shot-chat-new2048-numeric-v1'","'math500-stratified-zero-shot-chat-new2048-equivalence-v1'")
s=s.replace("'dataset':'openai/gsm8k'","'dataset':'EleutherAI/hendrycks_math'").replace("'dataset_config':'main'","'dataset_config':'all seven subjects'").replace("e53f048856ff4f594e959d75785d2c2d37b678ee","21a5633873b6a120296cce3e2df9d5550074f4a3").replace("'selection':'all, original dataset order'","'selection':json.loads((ROOT/'selection.json').read_text())")
s=s.replace("'prompt':'question as sole user content; no system message'","'prompt':'question + newline + Please reason step by step, and put your final answer within \\\\boxed{}.; sole user content; no system message'")
s=s.replace("'score':'numeric equality; final #### number, then Answer: number, then final numeric fallback','metric':'numeric_exact_match'","'score':'Math-Verify LatexExtractionConfig() then ExprExtractionConfig(); no_fallback; first_match; verify(gold,pred); pinned dependency versions in scoring-versions.json','metric':'mathematical_equivalence','scoring_versions':json.loads((ROOT/'scoring-versions.json').read_text())")
s=s.replace("project='gsm8k-zero-shot-matched'","project='math-transfer'").replace("'-chat2048-20260915'","'-math500-chat2048-20260915'").replace(' GSM8K 0-shot',' MATH stratified500 0-shot')
s=s.replace('assert target is not None','assert target').replace('pred==target','equivalent(pred,target)').replace('None if pred is None else str(pred)','None if not pred else str(pred)')
s=s.replace("'precision':'bfloat16'","'precision':'bfloat16','compute_dtype':'bfloat16','weight_dtype':'bfloat16','quantize_kvcache':False")
s=s.replace("'async_checkpointing=false'","'async_checkpointing=false','quantize_kvcache=false'")
(R/'eval_qwen.py').write_text(s)
w=Path('/home/rebecca/gsm8k-zero-shot-matched-20260915/wrapper.py').read_text().replace('gsm8k-zero-shot-matched-20260915','math-transfer-20260915')
w=w.replace("PYTHONUNBUFFERED='1'","PYTHONUNBUFFERED='1',PYTHONPATH=str(ROOT/'scoring-deps')")
(R/'wrapper.py').write_text(w)
compile(s,str(R/'eval_qwen.py'),'exec');compile(w,str(R/'wrapper.py'),'exec')
