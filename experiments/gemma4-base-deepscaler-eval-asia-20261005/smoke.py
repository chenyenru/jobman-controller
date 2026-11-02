"""Standalone-host smoke: one real shard on one host of an asia v6e-32, to check memory fit, sampling and outputs."""
import json,sys,time,uuid
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import controller as C
tpu,host,ep,tp,pdbs=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5])
n=next(x for x in C.cloud() if C.tpu_name(x)==tpu)
for i in range(len(n['networkEndpoints'])):
 C.remote(n,'python3 -c '+C.shlex.quote("import pathlib,json,sys;q=json.load(sys.stdin);pathlib.Path('"+str(C.P)+"/remote_agent.py').write_text(q['code'])"),dict(code=(C.P/'remote_agent.py').read_text()),worker=i)
session='smoke-'+uuid.uuid4().hex[:10]
task=dict(checkpoint=C.CKPT,experiment=C.E,total=64,wandb_id=f'{C.E}-smoke-{session}',zone=C.zone(n),region='asia-northeast1',process_count=1,device_count=4,local_device_count=4,accelerator='v6e-32 host (standalone 4 chips)',standalone_host=True,ici_fsdp_parallelism=4//(ep*tp),ici_expert_parallelism=ep,ici_tensor_parallelism=tp,per_device_batch_size=pdbs,shard_problems=4)
files={'evaluate.py':(C.P/'worker.py').read_text(),'checkpoint-source.json':(C.P/'checkpoint-source.json').read_text()}
print(C.agent(n,'launch',worker=host,session=session,files=files,task=task,tpu=tpu,run_id=session,experiment=C.E,worker_index=host,devices_expected=4,timeout=60))
job=dict(dataset='aime',start=0,size=4,key='aime/0000',lease=uuid.uuid4().hex)
print(C.agent(n,'assign',worker=host,session=session,assignment=job))
print('SESSION',session,flush=True)
