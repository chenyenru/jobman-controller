"""Continuous capacity recovery for the two explicitly authorized Europe slots."""
import fcntl,json,requests
from recover_v6e32 import Recovery,ROOT,Database,load_queue,CloudRuntime
TARGETS={
 'europe-west4-v6e16-20260914:0':('rebecca-jobman-europe-west4-v6e16-20260914-1','v6e-16'),
 'europe-west4-a-v6e8-extra2-20260913:1':('rebecca-europe-west4-a-v6e8-machine-2-r0914-cd6a6f','v6e-8'),
}
class EuropeRecovery(Recovery):
 STATUS_FILE='recover-europe-status.json'
 TARGET=2
 def __init__(self):
  self.db=Database();self.resources=[];self.locks=[]
  for name in ['recover-europe.lock','replace-europe-v6e16.lock','refresh-europe-extra.lock']:
   f=(ROOT/name).open('w');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);self.locks.append(f)
  validated=set()
  for rid,(name,accelerator) in TARGETS.items():
   r=self.db.resource(rid);q=self.db.queue(r['queue_name']);cfg=load_queue(q['config_path'])
   if r['tpu_name']!=name or (cfg.config.tpu.project,cfg.config.tpu.zone,cfg.config.tpu.accelerator,cfg.config.tpu.spot)!=('vision-mix','europe-west4-a',accelerator,True):raise RuntimeError('Authorized Europe identity or configuration changed: '+rid)
   contract=(cfg.config.storage.bucket,cfg.config.tpu.zone)
   if contract not in validated:CloudRuntime(cfg).validate_bucket_region();validated.add(contract)
   self.resources.append({**dict(r),'config_path':q['config_path'],'tpu':cfg.config.tpu.model_dump()})
  self.state_path=ROOT/'recover-europe-journal.json';self.state=json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
  self.session=requests.Session();self.token_deadline=0
if __name__=='__main__':EuropeRecovery().run()
