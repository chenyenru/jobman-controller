from ops import *
claim=json.loads((ROOT/'claim.json').read_text());i,n,a=binding();claim['coordinator']=n['networkEndpoints'][0]['ipAddress']
(ROOT/'claim.json').write_text(json.dumps(claim))
for name in ['common.py','claim.json','protocol.json','hf-source.json','import_checkpoint.py']:put(ROOT/name,(ROOT/name).read_bytes())
cmd=['sudo','-n','systemd-run','--unit=ngu-qwen-import-'+claim['run_id'][:8],'--uid=rebecca','--property=RuntimeMaxSec=7200','--property=WorkingDirectory='+str(ROOT),'bash','-c','/home/rebecca/gemma4-26b-gsm8k-runtime-v6e8-east5/venv/bin/python -u '+str(ROOT/'import_checkpoint.py')+' > '+str(ROOT/'import.log')+' 2>&1']
print(ssh(shlex.join(cmd)))
