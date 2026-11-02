from pathlib import Path
import json,hashlib,shutil
C=Path(__file__).parent;S=C.parent/'sync-grpo'
for n in ['objective.py']:(C/n).write_bytes((S/n).read_bytes())
p=json.loads((S/'protocol.json').read_text());prior=p['protocol_hash']
p['trainer'].update(ici_data_parallelism=8,ici_fsdp_parallelism=1,ici_tensor_parallelism=4,per_device_batch_size=.25,skip_jax_distributed_system=True,base_output_directory=str(C/'maxtext-output'))
p['engine']['tensor_parallel_size']=4
p['accepted_checkpoint_protocol_hashes']=sorted(set(p.get('accepted_checkpoint_protocol_hashes',[])+[prior]))
p['topology']={'accelerator':'v5p-64','workers':8,'local_devices':4,'global_devices':32,'training':'data8 x tensor4','rollout':'8 worker-local tensor4 engines; one synchronized policy','effective_batch_prompts':8,'completions_per_prompt':16,'training_microbatch':8,'accumulation_steps':16}
p['recovery']={'durable_tier':'shared region-local GCS bucket fallback; no writable durable attached disk','bucket':'rebecca_east5','region':'us-east5','save_interval_optimizer_steps':1,'bucket_upload_interval_optimizer_steps':1,'hf_upload_interval_optimizer_steps':5,'hf_final_upload':True,'target_max_lost_progress_seconds':900,'retention':'Preserve all unverified checkpoints; no cleanup before inventory review','max_failed_attempts_without_progress':3}
p['prior_protocol_hash']=prior;p.pop('protocol_hash',None);p['protocol_hash']=hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest();(C/'protocol.json').write_text(json.dumps(p,indent=2))
receipt=json.load(open('/home/rebecca/tpu-utilization-20260917/deepscaler-hf-durable-receipt.json'));(C/'hf-source.json').write_text(json.dumps(receipt,indent=2))
print('Protocol',p['protocol_hash'],'restore step',receipt['optimizer_step'])
