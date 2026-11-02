import os,sys,time,json,subprocess
from pathlib import Path
r=Path(__file__).parent;i=json.loads((r/'identity.json').read_text());assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==i['boot_id']
with (r/'setup.log').open('ab',buffering=0) as log:
 c=subprocess.Popen(['bash',str(r/'setup.sh')],stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'HOME':'/home/rebecca','PYTHONUNBUFFERED':'1'})
 while True:
  rc=c.poll();x={**i,'phase':'STAGING' if rc is None else ('SETUP_COMPLETE' if rc==0 else 'SETUP_FAILED'),'pid':c.pid,'exit_code':rc,'heartbeat_at':time.time()};t=r/'setup-status.tmp';t.write_text(json.dumps(x));os.replace(t,r/'setup-status.json')
  if rc is not None:break
  time.sleep(10)
sys.exit(rc)
