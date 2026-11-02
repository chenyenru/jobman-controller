"""Stage dev-opt4/source (no .git) to worker 7 and run pytest on CPU. usage: run_cpu.py <name> <pytest args...>"""
import hashlib,shlex,subprocess,sys
sys.path.insert(0,'/home/rebecca/geo3k-8b-v3-v5p64-20261011')
from control import *
name=sys.argv[1];args=' '.join(shlex.quote(a) for a in sys.argv[2:])
D=f'/home/rebecca/cpu-tests/{name}';TGZ=ROOT/f'analysis/cb-cpu/{name}.tgz'
subprocess.run(['tar','--exclude=__pycache__','--exclude=*.egg-info','--exclude=.git','--exclude=.ruff_cache','-czf',str(TGZ),'-C',str(ROOT/'dev-opt4'),'source'],check=True)
want=hashlib.sha256(TGZ.read_bytes()).hexdigest()
ssh(7,f'rm -rf {D} && mkdir -p {D}',60);scp_to(7,TGZ,f'{D}/src.tgz',300).check_returncode()
got=ssh(7,f'sha256sum {D}/src.tgz',60).stdout.split()[0];assert got==want,(got,want)
scp_to(7,ROOT/'config-train.yaml',f'{D}/config-train.yaml').check_returncode()
cmd=(f'cd {D} && tar xzf src.tgz && cd source && JAX_PLATFORMS=cpu PYTHONPATH={D}/source HF_HUB_OFFLINE=1 '
     f'timeout 3600 nice -n 10 {ROOT}/venv/bin/python -m pytest -q -p no:cacheprovider {args} > {D}/pytest.log 2>&1; echo EXIT $? >> {D}/pytest.log')
r=ssh(7,cmd,3700);print(ssh(7,f'tail -40 {D}/pytest.log',60).stdout)
scp_from(7,f'{D}/pytest.log',ROOT/f'analysis/cb-cpu/{name}.log')
