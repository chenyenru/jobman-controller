"""Region-local Gemma plans; never substitute fresh state for a missing restore."""
import copy,json,re
from pathlib import Path
ZONES=('europe-west4-a','us-central1-b','us-east5-b')
BUCKETS={'europe-west4':'rebecca_europe_west4','us-central1':'rebecca_central1','us-east5':'rebecca_east5'}
BASES={'europe-west4':'base-maxtext-24548b62-eager-west4-v1','us-central1':'base-maxtext-24548b62-eager-central-v1','us-east5':'base-maxtext-24548b62-v5p16-a2'}
class RestorePending(RuntimeError):pass

REGION_LOCAL_MAX_GAP=10

def region_local_step(plan,step,max_gap=REGION_LOCAL_MAX_GAP):
 """Highest step in [step-max_gap, step] already committed in plan's own bucket.

 MaxText restores the latest committed step under this branch's checkpoint
 directory, so a committed step here is directly resumable with no transfer.
 Exact object reads only; never lists the bucket.
 """
 import sys;sys.path.insert(0,'/home/rebecca/controller/central-recovery-20260920')
 from regional_reads import query   # reads run inside the bucket's own region
 uri=plan['output_uri'].rstrip('/')+'/'+plan['job_id']+'/checkpoints/actor'
 bucket,prefix=uri.removeprefix('gs://').split('/',1)
 steps=[s for s in range(step,max(0,step-max_gap)-1,-1) if s>0]
 found=query(bucket,exists=[f'{prefix}/{s}/{f}' for s in steps for f in ('_CHECKPOINT_METADATA','commit_success.txt')])['exists']
 for s in steps:
  if found[f'{prefix}/{s}/_CHECKPOINT_METADATA'] and found[f'{prefix}/{s}/commit_success.txt']:return s
 return None

def resolve(plan,state,node,root):
 zone=node['name'].split('/')[3];region=zone.rsplit('-',1)[0]
 if zone not in ZONES and not(zone in ('us-east5-a','us-central1-a') and node.get('acceleratorType','').startswith('v5p-')):raise ValueError('Zone outside approved policy')
 source=next((a.get('resolved_plan') for a in reversed(state.get('history',[])) if a.get('resolved_plan')),plan)
 oldregion=source['env']['TPU_ZONE'].rsplit('-',1)[0]
 result=copy.deepcopy(source)
 # Region/checkpoint lineage follows history, deployed code follows current plan.
 result['entry_sha256']=plan['entry_sha256']
 # Memory/topology repairs must not be undone by a historical placement.
 # Keep checkpoint paths and lineage from history; only overlay these controls.
 tuning={'train_micro_batch_size','ici_fsdp_parallelism','ici_tensor_parallelism',
         'ici_expert_parallelism','ici_context_parallelism','context_parallel_strategy',
         'context_parallel_load_balance'}
 result['command']=[a for a in result['command'] if a.split('=',1)[0] not in tuning]
 result['command'].extend(a for a in plan['command'] if a.split('=',1)[0] in tuning)
 if 'memory_repair' in plan:result['memory_repair']=copy.deepcopy(plan['memory_repair'])
 if region==oldregion:
  result['env']['TPU_ZONE']=zone;return result
 oldbucket=BUCKETS[oldregion];bucket=BUCKETS[region]
 def change(value):
  if isinstance(value,str):
   value=value.replace('gs://'+oldbucket+'/','gs://'+bucket+'/')
   for base in BASES.values():value=value.replace(base,BASES[region])
   return value
  if isinstance(value,list):return [change(x) for x in value]
  if isinstance(value,dict):return {k:change(v) for k,v in value.items()}
  return value
 result=change(result);result['env']['TPU_ZONE']=zone
 # A cross-region move re-decides the restore from scratch; never inherit the
 # previous placement's seed/fallback, which would seed into the wrong bucket.
 for key in ('regional_restore','regional_fallback','regional_origin'):result.pop(key,None)
 step=max(int(state.get('last_optimizer_step',0)),int(source.get('resume_request',{}).get('step',0)))
 # Where `step` was produced. After a regional placement the latest resolved plan
 # points at the destination it was moved to; if that placement never committed
 # `step` there, the state still lives upstream at its regional origin.
 origin_uri,origin_region=source['output_uri'],oldregion
 upstream=source.get('regional_origin') or {}
 if step and upstream.get('source_output_uri') and region_local_step(source,step,max_gap=0)!=step:
  origin_uri,origin_region=upstream['source_output_uri'],upstream['source_region']
 if step:
  # Cross-region policy (user, 2026-09-21): a committed checkpoint of this branch
  # already in the destination within REGION_LOCAL_MAX_GAP steps is resumed
  # directly; an HF publication of exactly `step` is preferred when one exists,
  # since it loses nothing; otherwise publish via the source-region relay.
  local=region_local_step(result,step)
  if local==step:
   (Path(root)/'regional-publication-needed.json').unlink(missing_ok=True)
   result['regional_origin']={'source_region':origin_region,'destination_region':region,'source_output_uri':origin_uri,'required_step':step,'already_committed_in_destination':True}
   return result
  # Select only an explicitly published version of this branch's required state.
  receipt_path=Path(root)/'regional-restore.json'
  receipt=json.loads(receipt_path.read_text()) if receipt_path.exists() else None
  if not receipt or receipt.get('step')!=step:
   try:
    from huggingface_hub import HfApi,hf_hub_download
    repo='dureduck/'+source['experiment_id']
    original=source.get('resume_request') or {}
    if step==original.get('step') and (Path(root)/'source-publication-manifest.json').exists():
     manifest=json.loads((Path(root)/'source-publication-manifest.json').read_text());revision=original['revision'];prefix=original['prefix'];repo=original['repo']
    else:
     text=(Path(root)/'publish_checkpoint.py').read_text()
     namespace=re.search(r"checkpoints/([^/]+)/",text).group(1)
     revision=HfApi().model_info(repo).sha;prefix=f'checkpoints/{namespace}/{step}'
     manifest=json.loads(Path(hf_hub_download(repo,prefix+'/publication-manifest.json',revision=revision,token=False)).read_text())
     if not manifest['checkpoint'].startswith(origin_uri.rstrip('/')+'/'):raise ValueError('Published checkpoint belongs to another lineage')
    assert manifest['checkpoint_step']==step and {'model_params','optimizer_state'}<=set(manifest['metadata']['item_handlers'])
    receipt=dict(step=step,source_output_uri=origin_uri,repo=repo,revision=revision,prefix=prefix,manifest=manifest)
    receipt_path.write_text(json.dumps(receipt,indent=2))
   except Exception as exc:
    receipt=None
  if (not receipt or receipt.get('step')!=step) and local is not None:
   (Path(root)/'regional-publication-needed.json').unlink(missing_ok=True)
   result['regional_fallback']={'from_step':step,'to_step':local,'lost_steps':step-local,'destination_region':region,
    'checkpoint':result['output_uri'].rstrip('/')+'/'+result['job_id']+'/checkpoints/actor/'+str(local)}
   result['regional_origin']={'source_region':origin_region,'destination_region':region,'source_output_uri':origin_uri,'required_step':local}
   return result
  if not receipt or receipt.get('step')!=step:
   request={'step':step,'source_region':origin_region,'destination_region':region,'source_output_uri':origin_uri,'experiment_id':source['experiment_id'],'required':'Public pinned full-state HF manifest of this branch; source-region CPU publication if missing'}
   p=Path(root)/'regional-publication-needed.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(request,indent=2));t.replace(p)
   raise RestorePending(f'WAITING_FOR_REGIONAL_CHECKPOINT: step {step} from {origin_region} to {region}; '+str(p))
  if receipt.get('source_output_uri')!=origin_uri:raise ValueError('Cross-region restore lineage mismatch')
  assert re.fullmatch('[a-f0-9]{40}',receipt['revision'])
  (Path(root)/'regional-publication-needed.json').unlink(missing_ok=True)
  result['regional_restore']=receipt
 result['regional_origin']={'source_region':origin_region,'destination_region':region,'source_output_uri':origin_uri,'required_step':step}
 return result
