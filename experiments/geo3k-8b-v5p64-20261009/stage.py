from control import *
import tarfile,hashlib
files=['source','config.yaml','protocol.json','protocol.sha256','train-order.json','prepare.sh','checkpoint_archive.py','eval_entry.py','worker.py','launch_worker.sh']
archive=ROOT/'staging.tar.gz'
def filt(t):
 parts=Path(t.name).parts
 if any(p in {'.git','__pycache__','.pytest_cache','.venv'} for p in parts):return None
 if t.issym():return None
 return t
with tarfile.open(archive,'w:gz') as tar:
 for f in files:tar.add(ROOT/f,arcname=f,filter=filt)
sha=hashlib.sha256(archive.read_bytes()).hexdigest()
def one(i):
 r=ssh(i,'mkdir -p '+str(ROOT));r.check_returncode()
 r=scp_to(i,archive,ROOT/'staging.tar.gz');r.check_returncode()
 setup=f'cd {ROOT} && echo "{sha}  staging.tar.gz" | sha256sum -c --status && tar -xzf staging.tar.gz --no-same-owner --no-same-permissions && exec bash {ROOT}/prepare.sh'
 cmd=f'nohup bash -c {shlex.quote(setup)} >{ROOT}/prepare.log 2>&1 </dev/null &'
 r=ssh(i,cmd);r.check_returncode();return i
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as p:print('Staging started on workers',list(p.map(one,range(8))),'archive',sha[:12])
