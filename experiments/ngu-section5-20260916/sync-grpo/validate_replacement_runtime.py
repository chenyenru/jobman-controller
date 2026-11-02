import json,shlex,time
from pathlib import Path
from replacement_transport import for_claim
R=Path(__file__).parent;t=for_claim(json.loads((R/'replacement-attempt.json').read_text())['run_id'])
code=r'''
import json,pathlib,os,subprocess,time
R=pathlib.Path('/home/rebecca/ngu-section5-20260916/sync-grpo');B=R.parent;T=pathlib.Path('/home/rebecca/gemma4-26b-gsm8k-runtime-v6e8-east5');U='/home/rebecca/.local/bin/uv'
with (R/'replacement-staging/preflight.log').open('ab',buffering=0) as log:
 commands=[[U,'venv','--python',str(T/'venv/bin/python'),str(B/'scorer-venv')],[U,'pip','install','--python',str(B/'scorer-venv/bin/python'),'sympy==1.14.0','antlr4-python3-runtime==4.11.0','mpmath==1.3.0']]
 for command in commands:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
 env=dict(os.environ,JAX_PLATFORMS='cpu',MAXTEXT_ROOT=str(T/'maxtext'),PYTHONPATH=str(B/'upstream'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
 result=subprocess.run([str(B/'scorer-venv/bin/python'),str(B/'score_batch.py')],input=json.dumps([{'text':r'Therefore \\boxed{42}','label':'42'},{'text':r'\\boxed{41}','label':'42'}]),env=env,text=True,capture_output=True,check=True,timeout=60)
 scores=json.loads(result.stdout)
 if [s['correct'] for s in scores]!=[True,False]:raise ValueError('Scorer regression failed')
 subprocess.run([str(T/'venv/bin/python'),str(R/'validate.py')],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=480)
receipt={'at':time.time(),'state':'RESOLVED_CONFIG_AND_SCORER_VALIDATED_CPU_ONLY','scorer_cases':2,'tpu_smoke_passed':False};(R/'replacement-staging/preflight.json').write_text(json.dumps(receipt));print(json.dumps(receipt))
'''
result=json.loads(t.ssh('python3 -c '+shlex.quote(code),timeout=600));(R/'replacement-staging/preflight.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
