from ops import *
from concurrent.futures import ThreadPoolExecutor
claim=json.loads((ROOT/'claim.json').read_text());tag=claim['run_id'][:8]+'-r'+str(int(sys.argv[1]) if len(sys.argv)>1 else 2)
T='/home/rebecca/gemma4-26b-gsm8k-runtime-v6e8-east5/venv/bin/python'
def launch(w):
 for name in ['agent.py','update.py','checkpoint_policy.py','protocol.json']:
  put(ROOT/name,(ROOT/name).read_bytes(),w)
 unit='ngu-qwen-multihost-'+tag+'-w'+str(w)
 command=shlex.join([T,'-u',str(ROOT/'agent.py'),str(w)])+' >> '+shlex.quote(str(ROOT/'agent.log'))+' 2>&1'
 args=['sudo','-n','systemd-run','--unit='+unit,'--uid=rebecca','--property=LimitMEMLOCK=infinity','--property=LimitNOFILE=1048576','--property=WorkingDirectory='+str(ROOT),'bash','-c',command]
 print(w,ssh(shlex.join(args),worker=w).strip(),flush=True)
put(ROOT/'broker.py',(ROOT/'broker.py').read_bytes())
args=['sudo','-n','systemd-run','--unit=ngu-qwen-coordinator-'+tag,'--uid=rebecca','--property=LimitMEMLOCK=infinity','--property=LimitNOFILE=1048576','--property=WorkingDirectory='+str(ROOT),'bash','-c',shlex.join([T,'-u',str(ROOT/'broker.py')])+' >> '+shlex.quote(str(ROOT/'coordinator.log'))+' 2>&1']
print(ssh(shlex.join(args)),flush=True)
with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(launch,range(8)))
