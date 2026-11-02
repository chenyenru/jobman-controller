import json,hashlib,sys
from pathlib import Path
R=Path(__file__).parent;sys.path.insert(0,str(R));from ops import *
p=json.loads((R/'protocol.json').read_text());p['topology']=dict(accelerator='v6e-32',workers=8,local_devices=4,global_devices=32,training='data8 x tensor4',rollout='8 worker-local tensor4 engines; one synchronized policy',effective_batch_prompts=8,completions_per_prompt=16,training_microbatch=8,accumulation_steps=16)
p['trainer']['base_output_directory']=str(R/'maxtext-output');p.pop('protocol_hash');p['protocol_hash']=hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':')).encode()).hexdigest();(R/'protocol.json').write_text(json.dumps(p,indent=2))
source=json.load(open('/tmp/deepscaler-step25.json'));assert source['step']==25 and source['protocol_hash']==p['parent_protocol_hash'] and source['seed']==p['seed'] and source['dataset_revision']==p['dataset_revision']
assert all(source[k].startswith('gs://rebecca_east5/') for k in ['weights','training'])
claim=json.loads((R/'claim.json').read_text());imported=dict(source,prefix='ngu-sync-grpo/multihost-20260919/'+claim['run_id'],bucket='rebecca_east5',source_committed_uri=source['weights'].rsplit('/',1)[0]+'/COMMITTED.json',restored_from_step=25)
(R/'imported.json').write_text(json.dumps(imported,indent=2))
f=R/'stage_workload.py';s=f.read_text().replace("'agent.py','broker.py']","'agent.py','broker.py','hf_publish.py','imported.json']");f.write_text(s)
from jobman.external import ExternalRuns
store=ExternalRuns(Database());row=next(x for x in store.rows(EID) if x['run_id']==claim['run_id']);detail=json.loads(row['detail']);detail.update(protocol_hash=p['protocol_hash'],checkpoint_source=source['weights'].rsplit('/',1)[0]+'/COMMITTED.json',last_durable_optimizer_step=25,checkpoint_upload_status='HF token staging not authorized on new destination; durable regional checkpoints enabled');store.observe(claim['claim_token'],'RUNNING',detail=json.dumps(detail))
print('Payload finalized: resume25, data8 x tensor4, 128 completions/update')
