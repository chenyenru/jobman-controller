from control import *
import hashlib
p=json.loads((ROOT/'protocol.json').read_text());audit=json.loads((ROOT/'input-audit.json').read_text())
p['input_audit']={k:v for k,v in audit.items() if k not in {'first_prompt','first_answer'}}
p['evaluation']['template_sha256']=audit['template_sha256'];p['evaluation']['evaluator_sha256']=audit['evaluator_sha256']
p['dataset']['fingerprints']=audit['dataset_fingerprints']
p['known_cross_framework_differences'].append('TPU uses image-only Qwen2VLProcessor wrapper for Qwen3-VL; GPU AutoProcessor image tensors/token expansion require runtime comparison. VERL clamps extreme low-variance KL values; the TPU Tunix estimator has its own implementation.')
p['recovery']['adapter_scope']='Same-placement transient failures only; relocation after TPU deletion remains a reported adapter gap'
p['file_sha256']={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in p['file_sha256']}
(ROOT/'protocol.json').write_text(json.dumps(p,indent=2,sort_keys=True)+'\n')
(ROOT/'protocol.sha256').write_text(hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()+'\n')
from jobman.database import Database
Database().record_workload_heartbeat(EXPERIMENT,job_id=None,phase='blocked-storage-approval',completed_units=None,total_units=80,detail=json.dumps(dict(protocol=str(ROOT/'protocol.json'),manifest_sha256=(ROOT/'protocol.sha256').read_text().strip(),blocker='Automatic approval review rejected persistent NFS export; temporary same-slice export approval pending',prepared_workers=8,focused_tests_passed=3,verl_config_schema_validated=True,log_pattern=str(ROOT/'logs/worker-{worker}.log'),status_pattern=str(ROOT/'status/worker-{worker}.json'))))
print('Manifest frozen; Jobman records staging complete and storage approval blocker')
