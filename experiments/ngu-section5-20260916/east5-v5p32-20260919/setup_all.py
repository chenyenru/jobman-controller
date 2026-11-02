from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess,sys
R=Path(__file__).parent
def one(w):
 with (R/f'setup-controller-worker-{w}.log').open('ab',buffering=0) as f:
  p=subprocess.run([sys.executable,str(R/'stage_setup.py'),str(w)],stdout=f,stderr=subprocess.STDOUT,timeout=1800)
 print('SETUP_DISPATCH',w,p.returncode,flush=True)
with ThreadPoolExecutor(max_workers=4) as p:list(p.map(one,range(4)))
