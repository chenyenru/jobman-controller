import subprocess,json,time,sys,os
from pathlib import Path
R=Path('/home/rebecca/math-autostart-20260915/gemma/worker');name=sys.argv[1];identity=json.loads((R/'run-identity.json').read_text());assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==identity['boot_id']
with (R/(name+'.log')).open('ab',buffering=0) as log:
 p=subprocess.Popen(['/bin/bash',str(R/(name+'.sh'))],stdout=log,stderr=subprocess.STDOUT)
 while True:
  rc=p.poll();x=dict(identity,phase=name.upper() if rc is None else ('SETUP_COMPLETE' if rc==0 else 'SETUP_FAILED'),child_pid=p.pid if rc is None else None,exit_code=rc,observed_at=time.time());target=R/(name+'-status.json');tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2)+'\n');os.replace(tmp,target)
  if rc is not None:break
  time.sleep(15)
sys.exit(rc)
