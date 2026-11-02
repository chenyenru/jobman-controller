from ops import *
from concurrent.futures import ThreadPoolExecutor
def prepare_ram(w):
 for n in ['checkpoint_policy.py','ensure_handoff_storage.py']:
  put(ROOT/n,(ROOT/n).read_bytes(),w)
 return ssh('python3 '+shlex.quote(str(ROOT/'ensure_handoff_storage.py')),worker=w)
with ThreadPoolExecutor(max_workers=WORKERS) as pool:
 for result in pool.map(prepare_ram,range(WORKERS)):print(result.strip(),flush=True)
claim=json.loads((ROOT/'claim.json').read_text());tag=claim['run_id'][:8]+'-r'+str(int(sys.argv[1]) if len(sys.argv)>1 else 2)
T='/home/rebecca/gemma4-26b-gsm8k-runtime-v6e8-east5/venv/bin/python'
def launch(w):
 for name in ['agent.py','update.py','checkpoint_policy.py','protocol.json','local_checkpoint_writer.py']:
  put(ROOT/name,(ROOT/name).read_bytes(),w)
 unit='ngu-qwen-multihost-'+tag+'-w'+str(w)
 command=shlex.join([T,'-u',str(ROOT/'agent.py'),str(w)])+' >> '+shlex.quote(str(ROOT/'agent.log'))+' 2>&1'
 args=['sudo','-n','systemd-run','--collect','--unit='+unit,'--uid=rebecca','--property=LimitMEMLOCK=infinity','--property=LimitNOFILE=1048576','--property=WorkingDirectory='+str(ROOT),'bash','-c',command]
 _unit=next(x.split('=',1)[1] for x in args if x.startswith('--unit='))
 ssh(shlex.join(['sudo','-n','systemctl','reset-failed',_unit])+' 2>/dev/null || true',worker=w)
 print(w,ssh(shlex.join(args),worker=w).strip(),flush=True)
put(ROOT/'checkpoint_policy.py',(ROOT/'checkpoint_policy.py').read_bytes())
put(ROOT/'protocol.json',(ROOT/'protocol.json').read_bytes())
put(ROOT/'broker.py',(ROOT/'broker.py').read_bytes())
args=['sudo','-n','systemd-run','--collect','--unit=ngu-qwen-coordinator-'+tag,'--uid=rebecca','--property=LimitMEMLOCK=infinity','--property=LimitNOFILE=1048576','--property=WorkingDirectory='+str(ROOT),'bash','-c',shlex.join([T,'-u',str(ROOT/'broker.py')])+' >> '+shlex.quote(str(ROOT/'coordinator.log'))+' 2>&1']
_unit=next(x.split('=',1)[1] for x in args if x.startswith('--unit='))
ssh(shlex.join(['sudo','-n','systemctl','reset-failed',_unit])+' 2>/dev/null || true')
print(ssh(shlex.join(args)),flush=True)
with ThreadPoolExecutor(max_workers=WORKERS) as pool:list(pool.map(launch,range(WORKERS)))
