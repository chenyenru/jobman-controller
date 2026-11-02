"""Register a user-designated, non-Jobman TPU as a discovered Jobman resource (bookkeeping only).

Mirrors rebecca_capacity.register_nodes: a STOPPED single-slot queue named after the node with the
node's real zone/accelerator/bucket, so controllers can claim it and observations have an identity.
Idempotent. Never provisions or touches the TPU.
"""
import hashlib,json,sys,yaml
from pathlib import Path
sys.path.insert(0,'/home/rebecca/repo/jobman')
from jobman.database import Database
from jobman.config import QueueConfig
NAME=sys.argv[1] if len(sys.argv)>1 else 'zhuangl-v5p-64';ZONE=sys.argv[2] if len(sys.argv)>2 else 'us-central1-a'
ACC=sys.argv[3] if len(sys.argv)>3 else 'v5p-64';BUCKET={'us-central1':'rebecca_central1','us-east5':'rebecca_east5','europe-west4':'rebecca_europe_west4'}[ZONE.rsplit('-',1)[0]]
db=Database()
with db.connect() as c:known={r['tpu_name']:r['id'] for r in c.execute('SELECT id,tpu_name FROM resources').fetchall()}
if NAME in known:print(json.dumps(dict(resource_id=known[NAME],already=True)));sys.exit()
q=yaml.safe_load(Path('/home/rebecca/geo3k-parity-20260919/existing-capacity.queue.yaml').read_text())
qid='rebecca-explicit-'+hashlib.sha256(('projects/vision-mix/locations/%s/nodes/%s'%(ZONE,NAME)).encode()).hexdigest()[:12]
q.update(name=qid,capacity=1,resource_name_prefix=qid);q['tpu'].update(zone=ZONE,accelerator=ACC,spot=False,runtime_version='v2-alpha-tpuv5');q['storage']['bucket']=BUCKET
cfg=QueueConfig.model_validate(q);payload=cfg.model_dump_json();path=Path('/home/rebecca/controller/central-recovery-20260920')/(qid+'.yaml');path.write_text(yaml.safe_dump(q,sort_keys=False))
db.register_queue(name=qid,config_path=str(path),config_json=payload,config_hash=hashlib.sha256(payload.encode()).hexdigest());db.mark_queue(qid,'STOPPED')
db.ensure_resources(qid,1,user='rebecca',resource_name_prefix=qid);rid=qid+':0';db.replace_absent_resource_identity(rid,NAME)
print(json.dumps(dict(resource_id=rid,identity=db.resource_observation_identity(rid))))
