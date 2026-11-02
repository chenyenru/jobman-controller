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
def main():
 from checkpoint_io import restore
 p=config();claim=json.loads((R/'claim.json').read_text())
 assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==claim['boot_id']
 assert json.loads((R/'launch-approved.json').read_text())['protocol_hash']==p['protocol_hash']
 from replacement_bootstrap import prepare
 start_step=prepare(R,claim,p,restore,run,save,required=os.environ.get('DEEPSCALER_REQUIRE_RECOVERY')=='1')
 for step in range(start_step,1000):
  work=R/f'step-{step:05d}'
  if not (work/'update.json').exists():
   # Recover a fully written transaction if the process died just before its marker.
   if all((work/n).exists() for n in ['weights/_METADATA','training/_METADATA','update-pending.json']):
    run('verify_checkpoint.py',step)
    receipt=json.loads((R/'checkpoint-restore-verified.json').read_text());assert receipt['optimizer_step']==step+1
    record=json.loads((work/'update-pending.json').read_text());assert record['protocol_hash']==p['protocol_hash']
    record['at']=time.time();save(work/'update.json',record)
    save(R/'latest-committed.json',dict(optimizer_step=step+1,at=record['at'],protocol_hash=p['protocol_hash']))
   else:
    # No complete full-state transaction exists; replay only this saved batch.
    idle()
    for name in ['weights','training','weights.orbax-checkpoint-tmp','training.orbax-checkpoint-tmp']:
     if (work/name).exists():shutil.rmtree(work/name)
    if step:restore(step)
    if not (work/'batch.json').exists():run('generate.py',step)
    assert shutil.disk_usage(R).free>55*1024**3 or step>0,'Insufficient checkpoint space'
    run('update.py',step)
  record=json.loads((work/'update.json').read_text())
  assert record['protocol_hash'] in p.get('accepted_checkpoint_protocol_hashes',[])+[p['protocol_hash']]
  if not (work/'durable.json').exists():run('durable.py',step+1)
  if not (work/'history.json').exists():run('history.py',step+1)
  if step==0:
   if not (R/'production-approved.json').exists():phase('SMOKE_REVIEW_REQUIRED',optimizer_step=1)
   while not (R/'production-approved.json').exists():time.sleep(10)
   assert json.loads((R/'production-approved.json').read_text())['protocol_hash']==p['protocol_hash']
 phase('COMPLETE',optimizer_step=1000)
if __name__=='__main__':
 try:main()
 except BaseException as e:
  phase('FAILED',error=str(e));raise
