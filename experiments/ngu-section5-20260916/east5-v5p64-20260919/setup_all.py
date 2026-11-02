import concurrent.futures,subprocess,sys
from pathlib import Path
C=Path(__file__).parent
def one(w):
 with (C/f'setup-controller-worker-{w}.log').open('w') as log:
  p=subprocess.run([sys.executable,str(C/'stage_setup.py'),str(w)],stdout=log,stderr=subprocess.STDOUT,timeout=900)
 print('SETUP_DISPATCH',w,p.returncode,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=7) as pool:list(pool.map(one,range(1,8)))
