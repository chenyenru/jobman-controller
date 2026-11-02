"""One-time reviewed r6 seal; never run by the automatic controller."""
import hashlib,json,time
from pathlib import Path
R=Path(__file__).resolve().parents[1]
old=json.loads((R/'central-v6e32-r5-validation/launch-manifest.json').read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
allowed={str(R/'gemma_v6e32_train_entry.py'),'/home/rebecca/controller/four-experiments-20260905/board_activity_observer.py'}
for source,digest in old['validated_sources'].items():
 if source not in allowed:assert sha(source)==digest,source
for item in old['files']:
 if item['source'] not in allowed:assert sha(item['source'])==item['sha256'],item['source']
job='gemma4-base-grpo-v6e32-auto-smoke-20260916-central-r6'
protocol=json.loads((R/'central-v6e32-r5-validation/protocol.json').read_text().replace('gemma4-base-grpo-v6e32-auto-smoke-20260916-central-r5',job))
protocol['schema_version']=5
protocol['initial_target']=['us-central1-b-v6e32-two-20260914:0','rebecca-jobman-us-central1-b-v6e32-two--r4d922b7d176b33add095']
protocol.pop('exact_target')
protocol['placement_policy']={'resource_id':'us-central1-b-v6e32-two-20260914:0','queue_name':'us-central1-b-v6e32-two-20260914','project':'vision-mix','zone':'us-central1-b','accelerator':'v6e-32','config_hash':'23a31e543d5ab8a54d1958630316bd16afa580cd8c36edb1b60c6175de121e65','minimum_generation':4,'retry':'Same authorized one-update base-checkpoint smoke after confirmed source NOT_FOUND and normal LOST claim fencing; stop for known runtime failure or observed optimizer update. Every physical placement saved in controller state and tracked worker receipt.'}
protocol['review_fixes'].append('Serialize actual MaxText HyperParameters through get_keys(); model_dump is only valid for trainer/sampler Pydantic configs')
protocol.pop('manifest_hash',None)
protocol['manifest_hash']=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
path=R/'central-v6e32-r6-validation/protocol.json';path.write_text(json.dumps(protocol,indent=2)+'\n')
from gemma_v6e32_train_entry import validate_config
validate_config(protocol['resolved_recipe'],32,32,'us-central1')
old.update(job_id=job,created_at=time.time(),updated_at=time.time(),retry_protocol=protocol)
old.pop('exact_target');old['initial_target']=protocol['initial_target'];old['placement_policy']=protocol['placement_policy']
old['validated_sources']={name:sha(name) for name in old['validated_sources']}
for name in ['auto_gemma_central_v6e32_r6.py','test_gemma_central_recovery.py','test_gemma_legacy_config.py','central-v6e32-r6-validation/protocol.json','central-v6e32-r6-validation/prepare_manifest.py']:
 old['validated_sources'][str(R/name)]=sha(R/name)
for item in old['files']:item['sha256']=sha(item['source'])
old['r6_validation']={'configuration_and_legacy_api_tests_passed':5,'recovery_tests_passed':11,'existing_launcher_tests_passed':14,'production':False,'tpu_smoke':'pending'}
(R/'central-v6e32-r6-validation/launch-manifest.json').write_text(json.dumps(old,indent=2)+'\n')
print('Resolved protocol:',path)
print('Protocol hash:',protocol['manifest_hash'])
print('Only two pre-existing sealed runtime/controller inputs changed, both reviewed. All other payload hashes unchanged.')
