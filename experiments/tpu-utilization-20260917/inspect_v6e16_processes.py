import sys,json,shlex,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path[:0]=['/home/rebecca/controller/four-experiments-20260905','/home/rebecca/grpo-gsm8k-20260912']
from board_cloud_reader import ExactTpuReader
from jobman.board_probe import _known_host_aliases
import auto_gemma_v6e32_smoke as t
P=Path(__file__).resolve().parent;r=json.loads((P/'selected-v6e16-access.json').read_text());n=ExactTpuReader().describe(r['identity']);assert n['id']==r['node_id'];a=_known_host_aliases(n,4,t.HOSTS)
def worker(w):
 pids=[x['pid'] for x in r['workers'][w]['evidence']['processes']]
 code='''import json,os
from pathlib import Path
out=[]
for pid in '''+repr(pids)+''':
 p=Path('/proc')/str(pid)
 if not p.exists():out.append({'pid':pid,'gone':True});continue
 args=(p/'cmdline').read_bytes().split(bytes([0]));args=[x.decode(errors='replace') for x in args if x]
 # Output only executable/script identity, never arbitrary argument values or environment.
 out.append({'pid':pid,'exe':os.readlink(p/'exe'),'argv_identity':args[:2], 'cwd':os.readlink(p/'cwd'),'cgroup':(p/'cgroup').read_text(),'status':[(x) for x in (p/'status').read_text().splitlines() if x.startswith(('Name:','PPid:','Uid:'))]})
print(json.dumps(out))'''
 return {'worker':w,'processes':json.loads(t.remote(n,a,w,'sudo -n python3 -c '+shlex.quote(code),timeout=40))}
with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(worker,range(4)))
out={'at':time.time(),'node_id':n['id'],'workers':rows};(P/'selected-v6e16-processes.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
