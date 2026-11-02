import subprocess,signal,fcntl,sys,shutil
from common import *
def idle():
 ds=[f'/dev/vfio/{i}' for i in range(8)]
 result=subprocess.run(['sudo','-n','fuser',*ds],capture_output=True,text=True)
 assert result.returncode==1 and not result.stdout.strip() and not result.stderr.strip(),'TPU owner still present'
def run(script,step):
 idle()
 proc=subprocess.Popen([str(T/'venv/bin/python'),'-u',str(R/script),str(step)],start_new_session=True)
 try:rc=proc.wait()
 finally:
  try:os.killpg(proc.pid,signal.SIGTERM)
  except ProcessLookupError:pass
 if rc:raise RuntimeError(f'{script} failed: {rc}')
 for i in range(30):
  try:idle();return
  except AssertionError:time.sleep(1)
 raise RuntimeError('Phase child devices not released')
if __name__=='__main__':
 try:
  run('update.py',1)
  run('verify_checkpoint.py',1)
  run('durable.py',2)
  run('history.py',1)
  run('history.py',2)
  phase('UNCACHED_OPTIMIZER_SMOKE_VERIFIED',optimizer_step=2)
 except BaseException as e:
  phase('FAILED',error=str(e));raise
