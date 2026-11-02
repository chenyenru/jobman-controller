from pathlib import Path
import json,shutil
D=Path(__file__).resolve().parent;R=D.parent
m=json.loads((R/'central-v6e32-r6-validation/launch-manifest.json').read_text())
for f in m['files']:
 p=Path(f['source'])
 if p.parent==R and p.suffix in ('.py','.sh'):shutil.copyfile(p,D/p.name)
def edit(name,pairs):
 p=D/name;s=p.read_text()
 for old,new in pairs:
  assert old in s,(name,old);s=s.replace(old,new)
 p.write_text(s)
# Isolated runtime: retain the corrected kernel/transfer code without altering
# the sealed central recipe. v5p-16 presents 2 workers x 4 JAX devices.
for name in ('external_entry.sh','run_nonpathways.sh'):
 edit(name,[(str(R),str(D))])
edit('run_nonpathways.sh',[('GEMMA_V6E32_SMOKE','GEMMA_V5P16_SMOKE')])
edit('run_nonpathways.sh',[( 'test "${TPU_ACCELERATOR:-}" = v6e-32','test "${TPU_ACCELERATOR:-}" = v5p-16'),('test "$TPU_WORKER_COUNT" = 8','test "$TPU_WORKER_COUNT" = 2'),('test "$total_device_count" = 32','test "$total_device_count" = 8')])
p=D/'run_nonpathways.sh';s=p.read_text();start=s.index('if [[ "${GEMMA_V5P16_SMOKE:-0}" == 1 ]]; then',s.index('topology_args=()'));end=s.index('\nfi',start)+3
block=s[start:end].replace('train_micro_batch_size=2','train_micro_batch_size=1').replace('ici_fsdp_parallelism=16','ici_fsdp_parallelism=4').replace('rollout_expert_parallelism=16','rollout_expert_parallelism=4').replace('# v6e-32: two prompts x eight generations divide FSDP16.','# v5p-16: one prompt x eight generations divides FSDP4.')
s=s[:start]+block+s[end:];p.write_text(s)
for name in ('gemma_v6e32_train_entry.py','gemma_safe_transfer.py','gemma_kernel_contract.py'):
 edit(name,[('GEMMA_V6E32_SMOKE','GEMMA_V5P16_SMOKE')])
edit('gemma_v6e32_train_entry.py',[
 ('train_micro_batch_size=2','train_micro_batch_size=1'),('ici_fsdp_parallelism=16','ici_fsdp_parallelism=4'),('rollout_expert_parallelism=16','rollout_expert_parallelism=4'),
 ('training_devices != 32 or sampling_devices != 32','training_devices != 8 or sampling_devices != 8'),('Exactly 32 colocated','Exactly 8 colocated'),
 ("[('actor',2,16),('reference',2,16),('rollout',16,1)]","[('actor',1,4),('reference',1,4),('rollout',16,1)]"),
 ("runner.mesh.shape.get('attn_dp_expert',1)<=1","runner.mesh.shape.get('expert',1)*runner.mesh.shape.get('model',1)<=1")])
edit('gemma_kernel_contract.py',[("'attn_dp_expert':4","'attn_dp_expert':1"),("'attention_batch_shards':4,'kernel_expert_shards':32","'attention_batch_shards':1,'kernel_expert_shards':8")])
# Copy the proven single-use launch machinery, specializing only the target,
# topology, region and isolated root.
shutil.copyfile(R/'auto_gemma_v6e32_smoke.py',D/'auto_gemma_v6e32_smoke.py')
edit('auto_gemma_v6e32_smoke.py',[
 ('import argparse','import argparse\nimport sys\nsys.path.append('+repr(str(R))+')'),
 ('from launch_qwen_pair import ROOT, atomic_text, sha256','from launch_qwen_pair import atomic_text, sha256\nROOT=Path(__file__).resolve().parent'),
 ("JOB = EXPERIMENT+'-r2'","JOB = EXPERIMENT+'-v5p16-r091'"),
 ("REGION = 'us-central1'","REGION = 'us-east5'"),("BUCKET = 'rebecca_central1'","BUCKET = 'rebecca_east5'"),
 ("MANIFEST = ROOT/'v6e32-smoke-validation/auto-launch-manifest.json'","MANIFEST = ROOT/'launch-manifest.json'"),
 ('gs://rebecca_central1/afterpretraining/grpo-gsm8k/smoke/','gs://rebecca_east5/afterpretraining/grpo-gsm8k/smoke/'),
 ('gs://rebecca_central1/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-eager-central-v1/0/_CHECKPOINT_METADATA','gs://rebecca_east5/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-v5p16-a2/0/_CHECKPOINT_METADATA'),
 ("'v6e-32'","'v5p-16'"),('len(node.get(\'networkEndpoints\',[]))!=8','len(node.get(\'networkEndpoints\',[]))!=2'),
 ('node,8,HOSTS','node,2,HOSTS'),('0<=worker<8','0<=worker<2'),('workers=8','workers=2'),('range(8)','range(2)'),
 ("TPU_WORKER_COUNT='8'","TPU_WORKER_COUNT='2'"),("OUTPUT,'8'","OUTPUT,'2'"),('GEMMA_V6E32_SMOKE','GEMMA_V5P16_SMOKE'),
 ("or REGION not in existing.get('allowed_regions',[])\n                        or existing.get('compatible_accelerators')!=['v5p-16']","or not set(existing.get('compatible_accelerators',[])) <= {'v6e-32','v5p-16'}"),
 ("existing['assigned_resource_ids']=[state['resource_id']]","existing['assigned_resource_ids']=[state['resource_id']]\n                existing['allowed_regions']=sorted(set(existing['allowed_regions'])|{REGION})\n                existing['compatible_accelerators']=sorted(set(existing['compatible_accelerators'])|{'v5p-16'})\n                existing.setdefault('artifact_buckets',{})[REGION]=[BUCKET]"),
 ('eight-worker central1 v6e-32','two-worker east5 v5p-16'),('All eight','Both'),('all eight','both')])
shutil.copyfile(R/'auto_gemma_central_v6e32_r6.py',D/'recovery.py')
edit('recovery.py',[
 ("RESOURCE='us-central1-b-v6e32-two-20260914:0'","RESOURCE='olmo31-aime24-v5p16-x4-20260905-r1:3'"),
 ("QUEUE='us-central1-b-v6e32-two-20260914'","QUEUE='olmo31-aime24-v5p16-x4-20260905-r1'"),
 ('23a31e543d5ab8a54d1958630316bd16afa580cd8c36edb1b60c6175de121e65','1883a8445cfa469fe3b2bdae93be6975e53bc9263b14d8c05cf57aee1d9cbb10'),
 ("JOB=launch.EXPERIMENT+'-central-r6'","JOB=launch.EXPERIMENT+'-v5p16-r091'"),
 ('us-central1-b','us-east5-a'),('v6e-32','v5p-16'),("identity['generation']<4","identity['generation']<7"),
 ('us-central1','us-east5'),('rebecca_central1','rebecca_east5'),("launch.ROOT/'central-v6e32-r6-validation/launch-manifest.json'","launch.ROOT/'launch-manifest.json'"),
 ('len(workers)==8','len(workers)==2'),('node,8,launch.HOSTS','node,2,launch.HOSTS'),('max_workers=8','max_workers=2'),('range(8)','range(2)')])
print('Prepared isolated v5p16 runtime and launcher at',D)
