"""Assemble claim-bound launch prerequisites from independently verified facts."""
import hashlib,json,math

def assemble(attempt,worker,config,runtime,storage,auth,observer,manifest,now):
    records=(worker,config,runtime,storage,auth,observer)
    for record in records:
        if record.get('run_id')!=attempt['run_id'] or record.get('cloud_node_id')!=attempt['cloud_node_id'] or record.get('identity')!=attempt['identity']:
            raise ValueError('Prerequisite identity mismatch')
        stamp=record.get('verified_at')
        if type(stamp) not in (int,float) or not math.isfinite(stamp) or not 0<=now-stamp<=120:raise ValueError('Prerequisite verification expired')
    required=((worker,'all_devices_idle'),(worker,'exclusive_claim'),(config,'full_config_checked'),(runtime,'runtime_hashes_verified'),(storage,'region_local_checkpoint_verified'),(auth,'wandb_authenticated'),(observer,'tracked_observer_registered'))
    if any(record.get(key) is not True for record,key in required):raise ValueError('A launch prerequisite is unverified')
    if storage.get('region')!='us-east5' or storage.get('bucket')!='rebecca_east5':raise ValueError('Checkpoint locality mismatch')
    if auth.get('entity')!='yec01764' or auth.get('project')!='gemma4-gsm8k-distilled-sft':raise ValueError('W&B destination differs')
    if config.get('restore_step')!=attempt['restore_step']:raise ValueError('Restore configuration differs')
    if runtime.get('resolved_config_sha256')!=config.get('resolved_config_sha256') or not config.get('resolved_config_sha256'):raise ValueError('Runtime and resolved configuration are not bound')
    if not worker.get('boot_id') or any(r.get('boot_id')!=worker['boot_id'] for r in records):raise ValueError('Worker rebooted between checks')
    raw=manifest if isinstance(manifest,bytes) else manifest.encode();payload=json.loads(raw)
    digest=hashlib.sha256(raw).hexdigest()
    if config.get('payload_manifest_sha256')!=digest or runtime.get('payload_manifest_sha256')!=digest:raise ValueError('Payload changed after validation')
    output={k:attempt[k] for k in ['run_id','resource_id','cloud_node_id','cloud_create_time','identity']}
    output.update(verified_at=min(r['verified_at'] for r in records),tpu_name=attempt['identity']['tpu_name'],exact_identity_verified=True,boot_id=worker['boot_id'],payload_manifest_sha256=digest,payload_hashes={k:v['sha256'] for k,v in payload['files'].items()})
    output.update({key:True for _,key in required})
    return output
