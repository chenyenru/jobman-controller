"""Validated controller-side staging/launch transport for East5 RLVR.

This file is an artifact consumed by ``rlvr_recovery.py``.  It never creates,
stops, deletes, or reconfigures TPU resources.  Model and dataset bytes are
downloaded by the TPU-local bootstrap directly from Hugging Face; only the
small validated source/config artifacts transit the controller.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import time

CONTRACT='rlvr-east5-v6e32-controller-v1'
TOPOLOGIES={
    'v6e-32':dict(zone='us-east5-b',worker_count=8,device_count=32,
                  contract=CONTRACT,mesh=[4,2,1,2,2]),
    'v5p-128':dict(zone='us-east5-a',worker_count=16,device_count=64,
                   contract='rlvr-east5-v5p128-controller-v1',mesh=[4,2,1,2,4]),
}


def partition_workers(resource):
    value = resource.get('partition')
    if value is None:
        return None
    layout = value['layout']
    raw = json.dumps(layout, sort_keys=True, separators=(',', ':')).encode()
    if (value.get('layout_sha256') != hashlib.sha256(raw).hexdigest()
            or type(value.get('group')) is not int or value.get('group') not in (0, 1)
            or layout.get('contract') != 'v6e64-two-4x8-groups-v1'
            or resource.get('accelerator') != 'v6e-64'
            or any(layout['resource'].get(k) != resource.get(k) for k in
                   ('resource_id','tpu_name','project','zone','accelerator'))):
        raise RuntimeError('partition manifest does not match the physical TPU')
    groups = layout['groups']
    if (len(groups) != 2 or any(len(g) != 8 for g in groups)
            or {w['worker'] for g in groups for w in g} != set(range(16))):
        raise RuntimeError('partition manifest does not cover sixteen distinct workers')
    return groups[value['group']]


def physical_worker(resource, index):
    workers = partition_workers(resource)
    if workers is not None and (type(index) is not int or not 0 <= index < 8):
        raise RuntimeError('logical worker rank must be within the selected group')
    return workers[index]['worker'] if workers is not None else index


def partition_environment(resource, index):
    workers = partition_workers(resource)
    if workers is None:
        return {}
    return {'JOBMAN_TPU_PARTITION': json.dumps(resource['partition'], sort_keys=True, separators=(',', ':')),
            'JOBMAN_TPU_LOGICAL_RANK': str(index)}


def partition_command(resource, index, command):
    workers = partition_workers(resource)
    if workers is None:
        return command
    env = partition_environment(resource, index)
    return ('test "$(cat /proc/sys/kernel/random/boot_id)" = ' + shlex.quote(workers[index]['boot_id'])
            + ' && env ' + ' '.join(shlex.quote(k+'='+v) for k,v in env.items())
            + ' bash -lc ' + shlex.quote(command))


def partition_node(resource, node):
    workers = partition_workers(resource)
    if workers is None:
        return node
    endpoints = node.get('networkEndpoints', [])
    if node.get('acceleratorType') != 'v6e-64' or len(endpoints) != 16:
        raise RuntimeError('partition parent must have sixteen physical endpoints')
    if any(endpoints[w['worker']].get('ipAddress') != w['address'] for w in workers):
        raise RuntimeError('partition endpoint incarnation changed')
    return dict(node, networkEndpoints=[endpoints[w['worker']] for w in workers])


def logical_accelerator(resource):
    return 'v6e-32' if partition_workers(resource) is not None else resource['accelerator']


def claim_placement(resource):
    workers = partition_workers(resource)
    if workers is None:
        return None
    return dict(worker_ids=[w['worker'] for w in workers],tpu_name=resource['tpu_name'],
                partition=resource['partition'])


def topology(resource):
    if partition_workers(resource) is not None and resource.get('zone')=='asia-northeast1-b':
        return dict(TOPOLOGIES['v6e-32'],zone='asia-northeast1-b',contract='rlvr-asia-northeast1-v6e32-controller-v1')
    spec=TOPOLOGIES.get(logical_accelerator(resource))
    if resource.get('accelerator')=='v6e-32' and resource.get('zone')=='europe-west4-a':
        return dict(TOPOLOGIES['v6e-32'],zone='europe-west4-a',
                    contract='rlvr-europe-west4-v6e32-controller-v1')
    if spec is None or resource.get('zone')!=spec['zone']:
        raise RuntimeError('unsupported exact East5 RLVR topology')
    return spec


def regional_policy(resource):
    topology(resource)
    if resource.get('zone')=='asia-northeast1-b' and partition_workers(resource) is not None:
        return dict(bucket='rebecca_asia_northeast1',region='asia-northeast1',
            experiment_id='posttraining88k-rlvr-grpo-20260905',final_repo='dureduck/Olmo-3-7B-PostTraining9.8K-RLVR-GRPO')
    eid = resource.get('experiment_id', '')
    if re.fullmatch(r'olmo3-rlvr-replica-20260908-[0-9]{2}', eid):
        region = 'europe-west4' if resource['zone'] == 'europe-west4-a' else 'us-east5'
        return dict(bucket='rebecca_europe_west4' if region == 'europe-west4' else 'rebecca_east5',
                    region=region, experiment_id=eid,
                    final_repo='dureduck/Olmo-3-7B-PostTraining9.8K-RLVR-GRPO-' + eid)
    if resource['zone']=='europe-west4-a':
        return dict(bucket='rebecca_europe_west4',region='europe-west4',
            experiment_id='olmo3-base-posttraining98k-rlvr-europe-v6e32-20260907',
            final_repo='dureduck/Olmo-3-7B-PostTraining9.8K-RLVR-GRPO-v6e32-Europe')
    # Keep the original logical experiment identity on its authorized
    # same-topology replacement; storage locality follows the actual zone.
    if (resource.get('experiment_id') == 'olmo3-base-posttraining98k-rlvr-europe-v6e32-20260907'
            and resource['accelerator'] == 'v6e-32'):
        return dict(bucket='rebecca_east5',region='us-east5',
            experiment_id=resource['experiment_id'],
            final_repo='dureduck/Olmo-3-7B-PostTraining9.8K-RLVR-GRPO-v6e32-Europe')
    return dict(bucket='rebecca_east5',region='us-east5',
        experiment_id='posttraining88k-rlvr-grpo-20260905',
        final_repo='dureduck/Olmo-3-7B-PostTraining9.8K-RLVR-GRPO')

REMOTE_BASE='/home/rebecca/four-experiments-20260905/rlvr'
BOOTSTRAP_ROOT_SCHEME='source-sha256-worker-v1'


def exact_json(path,limit=1024*1024):
    path=Path(path)
    data=path.read_bytes()
    if len(data)>limit:raise RuntimeError('launcher input exceeds exact size bound')
    return json.loads(data)


RLZERO_NAME='olmo3-7b-rlzero-math-reference'
RLZERO_CHECK='rlzero-32x8-16k-token-loss-tis2-active-sampler-exact-resume-v1'
RLZERO_PARAMETERS=dict(name=RLZERO_NAME,learning_rate=1e-6,lr_schedule='constant',kl_beta=0.0,
    global_prompt_batch=32,rollouts_per_prompt=8,optimizer_updates=2000,prompt_cap=2048,
    completion_tokens=16384,temperature=1.0,clip_lower=0.2,clip_upper=0.272,tis_cap=2.0,
    minibatches=1,mask_truncated_completions=False,seed=1,active_sampling=True,no_resampling_pass_rate=0.875,
    adam_beta1=0.9,adam_beta2=0.999,adam_epsilon=1e-8,weight_decay=0.0)

def validate_recipe(config):
    recipe=config.get('recipe')
    if recipe is None:return False
    if not isinstance(recipe,dict) or any(recipe.get(k)!=v for k,v in RLZERO_PARAMETERS.items()):
        raise RuntimeError('unrecognized or incomplete RL-Zero recipe')
    if (config.get('recipe_adapter')!='rlzero-v6e32-v2' or config.get('accelerator')!='v6e-32' or config.get('prompt_cap')!=2048
            or config.get('learning_rate')!=1e-6 or config.get('beta')!=0):
        raise RuntimeError('RL-Zero outer launch config differs from scientific recipe')
    return True


def valid_context(path,*,allow_pending=False):
    context_path=Path(path);value=exact_json(context_path)
    resource=value['resource'];run=value['run']
    spec=topology(resource)
    if (value.get('contract')!=spec['contract'] or resource.get('project')!='vision-mix'
            or not re.fullmatch(r'[0-9a-f]{32}',run.get('run_id',''))
            or time.time()>=value.get('deadline',0)):
        raise RuntimeError('expired or invalid East5 RLVR launch context')
    for name in ('source','config','controller_launcher'):
        artifact_path=Path(value['artifacts'][name])
        if not artifact_path.is_absolute() or not artifact_path.is_file():raise RuntimeError('missing immutable launcher artifact')
    config=exact_json(value['artifacts']['config'])
    rlzero=validate_recipe(config)
    required=dict(version=1,zone=resource['zone'],accelerator=logical_accelerator(resource),worker_count=spec['worker_count'],
                  learning_rate=1e-6,beta=0.0 if rlzero else 0.04,checkpoint_every=25)
    if resource['accelerator']=='v5p-128':
        required.update(global_device_count=spec['device_count'],mesh=spec['mesh'])
    if any(config.get(key)!=expected for key,expected in required.items()):
        raise RuntimeError('launcher config differs from the validated production recipe')
    for key in ('source_sha256','prompt_cap'):
        if key=='source_sha256' and not re.fullmatch(r'[0-9a-f]{64}',str(config.get(key,''))):
            raise RuntimeError('source archive digest missing')
        if key=='prompt_cap' and (type(config.get(key)) is not int or not 1<=config[key]<=32768):
            raise RuntimeError('validated prompt cap missing')
    if (config.get('source_subdir')!='AfterPretraining'
            or config.get('bootstrap_root_scheme')!=BOOTSTRAP_ROOT_SCHEME
            or not re.fullmatch(r'/home/rebecca/[A-Za-z0-9_./-]*python3\.12',str(config.get('bootstrap_python','')))
            or config.get('hf_token_file')!='/home/rebecca/.cache/huggingface/token'
            or not str(config.get('checkpoint_dir','')).startswith('gs://'+regional_policy(resource)['bucket']+'/afterpretraining/rlvr/')
            or type(config.get('coordinator_port')) is not int or not 1024<=config['coordinator_port']<=65535
            or config.get('final_repo')!=regional_policy(resource)['final_repo']):
        raise RuntimeError('unsafe runtime path, checkpoint, coordinator or final repository')
    source=Path(value['artifacts']['source'])
    if hashlib.sha256(source.read_bytes()).hexdigest()!=config['source_sha256']:
        raise RuntimeError('source archive changed')
    resume=value.get('resume',{'mode':'fresh','start_step':0,'checkpoint_path':None})
    if resume.get('producer_plan_sha256') is not None and not re.fullmatch(r'[0-9a-f]{64}',str(resume['producer_plan_sha256'])):
        raise RuntimeError('invalid producer plan identity')
    allowed=resume.get('allowed_producer_run_ids',[])
    if (resume.get('mode') in {'recovery-pending','resume'}
            and (not isinstance(allowed,list) or not allowed or len(set(allowed))!=len(allowed)
                 or any(not re.fullmatch(r'[0-9a-f]{32}',str(item)) for item in allowed))):
        raise RuntimeError('invalid LOST ancestor chain')
    if resume.get('mode')=='recovery-pending':
        if (not allow_pending or type(resume.get('last_trustworthy_progress')) is not int
                or resume['last_trustworthy_progress']<1
                or not re.fullmatch(r'[0-9a-f]{32}',str(resume.get('previous_run_id','')))
                or resume.get('previous_run_id') not in resume.get('allowed_producer_run_ids',())):
            raise RuntimeError('invalid pending recovery identity')
    elif resume.get('mode')=='fresh':
        if resume.get('start_step')!=0 or resume.get('checkpoint_path') is not None:
            raise RuntimeError('invalid fresh-start identity')
    elif resume.get('mode')=='resume':
        step=resume.get('start_step');checkpoint=str(resume.get('checkpoint_path','')).rstrip('/')
        producer=resume.get('producer_run_id')
        ancestor_base=config['checkpoint_dir'].rstrip('/')+'/attempts/'+str(producer)
        if (type(step) is not int or not 0<step<(2000 if rlzero else 1236)
                or checkpoint!=ancestor_base+f'/run-{step}'
                or resume.get('marker_uri')!=ancestor_base+f'/jobman-checkpoint-receipts/run-{step}.json'
                or type(resume.get('marker_generation')) is not int or resume['marker_generation']<1
                or not re.fullmatch(r'[0-9a-f]{64}',str(resume.get('marker_sha256','')))
                or producer not in resume.get('allowed_producer_run_ids',())):
            raise RuntimeError('invalid exact production resume identity')
    else:raise RuntimeError('unknown production resume mode')
    plan_path=context_path.with_name('plan.json');plan=exact_json(plan_path,8*1024*1024)
    raw=plan_path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=value.get('plan_sha256'):
        raise RuntimeError('immutable staged plan changed')
    payload={key:item for key,item in plan.items() if key!='production_validation'}
    canonical=json.dumps(payload,sort_keys=True,separators=(',',':')).encode()
    production_plan_sha256=hashlib.sha256(canonical).hexdigest()
    deployment=plan.get('deployment',{})
    actual_artifacts={name:hashlib.sha256(Path(value['artifacts'][name]).read_bytes()).hexdigest()
                      for name in ('source','config','controller_launcher')}
    if (plan.get('zone')!=resource['zone'] or plan.get('accelerator')!=resource['accelerator']
            or deployment.get('contract')!=spec['contract']
            or any(deployment.get(name,{}).get('sha256')!=digest
                   for name,digest in actual_artifacts.items())):
        raise RuntimeError('context artifacts differ from the exact plan deployment')
    receipt_spec=plan.get('production_validation',{}).get('receipt',{})
    receipt=Path(str(receipt_spec.get('path','')))
    if (not receipt.is_absolute() or not receipt.is_file()
            or not re.fullmatch(r'[0-9a-f]{64}',str(receipt_spec.get('sha256','')))
            or hashlib.sha256(receipt.read_bytes()).hexdigest()!=receipt_spec['sha256']):
        raise RuntimeError('immutable production receipt changed')
    receipt_value=exact_json(receipt,8*1024*1024)
    if (receipt_value.get('status')!='COMPLETE' or receipt_value.get('contract')!=spec['contract']
            or receipt_value.get('plan_sha256')!=production_plan_sha256
            or receipt_value.get('artifact_sha256')!=actual_artifacts):
        raise RuntimeError('production receipt does not bind the context artifacts')
    value['_production_receipt']=str(receipt)
    value['_production_plan_sha256']=production_plan_sha256
    return value,config


def bootstrap_root(config,index):
    digest=str(config.get('source_sha256',''))
    if (config.get('bootstrap_root_scheme')!=BOOTSTRAP_ROOT_SCHEME
            or not re.fullmatch(r'[0-9a-f]{64}',digest)
            or type(index) is not int or not 0<=index<config.get('worker_count',8)):
        raise RuntimeError('invalid source-bound bootstrap identity')
    return f'/home/rebecca/posttraining8k-rlvr-bootstrap-{digest}-{index}'


def gcloud(resource,index,verb,*arguments,timeout):
    command=['gcloud','compute','tpus','tpu-vm',verb]
    if verb=='scp':command.extend(arguments)
    else:command.append(resource['tpu_name']);command.extend(arguments)
    topology(resource)
    command.extend(['--project=vision-mix','--zone='+resource['zone'],'--worker='+str(physical_worker(resource,index))])
    result=subprocess.run(command,capture_output=True,text=True,timeout=timeout)
    if result.returncode:raise RuntimeError('bounded TPU transport failed: stderr='+result.stderr[-1000:]+' stdout='+result.stdout[-2000:])
    return result.stdout


def ssh(resource,index,command,timeout):
    return gcloud(resource,index,'ssh','--command='+partition_command(resource,index,command),timeout=timeout)


def prepare_worker(context,config,index):
    remaining=max(1,int(context['deadline']-time.time()))
    resource=context['resource'];run_id=context['run']['run_id']
    remote=f'{REMOTE_BASE}/{run_id}/stage-{index}'
    source=context['artifacts']['source'];configuration=context['artifacts']['config']
    if hashlib.sha256(Path(source).read_bytes()).hexdigest()!=config['source_sha256']:
        raise RuntimeError('source archive changed before TPU preparation')
    # Run-specific paths are create-once. An ambiguous prior transport blocks.
    make=(f'umask 077; test ! -e {shlex.quote(remote)}; mkdir -p {shlex.quote(remote)}')
    ssh(resource,index,make,min(remaining,60))
    gcloud(resource,index,'scp',source,configuration,resource['tpu_name']+':'+remote+'/',timeout=min(remaining,300))
    archive=remote+'/'+Path(source).name;remote_config=remote+'/'+Path(configuration).name
    python=config['bootstrap_python']
    extract=("import hashlib,json,os,tarfile;from pathlib import Path;"
        f"a=Path({archive!r});c=json.loads(Path({remote_config!r}).read_text());"
        "assert hashlib.sha256(a.read_bytes()).hexdigest()==c['source_sha256'];"
        "t=tarfile.open(a);m=t.getmembers();"
        "assert m and all(not x.name.startswith('/') and '..' not in Path(x.name).parts and (x.isdir() or x.isfile()) for x in m);"
        f"t.extractall({remote!r}+'/repo');t.close()")
    ssh(resource,index,'python3 -c '+shlex.quote(extract),min(remaining,120))
    root=bootstrap_root(config,index)
    entry=remote+'/repo/'+config['source_subdir']+'/posttraining/rlvr/bootstrap_full_mixture.sh'
    command=(f'RLVR_BOOTSTRAP_PYTHON={shlex.quote(python)} {shlex.quote(entry)} '
             f'--root {shlex.quote(root)} --zone {shlex.quote(resource["zone"])} --accelerator {shlex.quote(logical_accelerator(resource))} --worker-index {index} '
             f'--hf-token-file {shlex.quote(config["hf_token_file"])}')
    output=ssh(resource,index,command,max(1,int(context['deadline']-time.time())))
    record=json.loads(output.strip().splitlines()[-1])
    if record.get('status')!='ASSETS_AND_CPU_CONTRACTS_READY' or record.get('production_validated') is not False:
        raise RuntimeError('TPU-local preparation did not finish in the fail-closed state')
    return index


def coordinator_ip(resource,timeout):
    command=['gcloud','compute','tpus','tpu-vm','describe',resource['tpu_name'],'--project=vision-mix',
             '--zone='+resource['zone'],'--format=json']
    result=subprocess.run(command,capture_output=True,text=True,timeout=timeout)
    if result.returncode:raise RuntimeError('fresh TPU endpoint read failed')
    endpoints=partition_node(resource,json.loads(result.stdout)).get('networkEndpoints',[])
    if len(endpoints)!=topology(resource)['worker_count']:raise RuntimeError('expected complete fresh TPU network endpoints')
    ip=endpoints[0].get('ipAddress','')
    if not re.fullmatch(r'(?:\d{1,3}\.){3}\d{1,3}',ip):raise RuntimeError('coordinator IP is invalid')
    return ip


def launch_worker(context,config,index,coordinator):
    remaining=max(1,int(context['deadline']-time.time()))
    resource=context['resource'];run_id=context['run']['run_id']
    stage=f'{REMOTE_BASE}/{run_id}/stage-{index}'
    root=bootstrap_root(config,index)
    repo=stage+'/repo/'+config['source_subdir']
    receipt=context['_production_receipt'];remote_receipt=stage+'/'+Path(receipt).name
    gcloud(resource,index,'scp',receipt,resource['tpu_name']+':'+stage+'/',timeout=min(remaining,180))
    run_root=f'/home/rebecca/posttraining8k-rlvr-production-{run_id}'
    env={
        'JOBMAN_RLVR_RUN_ID':run_id,'RLVR_PYTHON':root+'/venv/bin/python','RLVR_RUN_ROOT':run_root,
        'RLVR_MODEL_PATH':root+'/model','RLVR_TOKENIZER_PATH':root+'/tokenizer',
        'RLVR_DATA_PATH':root+'/data/train-00000-of-00001.parquet','RLVR_ASSET_MANIFEST':root+'/asset-manifest.json',
        'RLVR_CHECKPOINT_DIR':config['checkpoint_dir'].rstrip('/')+'/attempts/'+run_id,
        'RLVR_COORDINATOR_ADDRESS':coordinator,
        'RLVR_PROCESS_INDEX':str(index),'RLVR_PROMPT_CAP':str(config['prompt_cap']),
        'RLVR_LEARNING_RATE':str(config['learning_rate']),'RLVR_BETA':str(config['beta']),
        'RLVR_CHECKPOINT_EVERY':str(config['checkpoint_every']),'RLVR_ZONE':resource['zone'],
        'RLVR_ACCELERATOR':logical_accelerator(resource),
        'RLVR_LAUNCH_DEADLINE':str(int(context['deadline']))}
    env.update(partition_environment(resource,index))
    if validate_recipe(config):env['RLVR_RECIPE']=RLZERO_NAME
    env.update(RLVR_PRODUCTION_RECEIPT=remote_receipt,RLVR_PLAN_SHA256=context['_production_plan_sha256'])
    resume=context.get('resume',{'mode':'fresh','start_step':0,'checkpoint_path':None})
    env['RLVR_RESUME_STEP']=str(resume['start_step'])
    if resume['start_step']:env['RLVR_RESUME_CHECKPOINT']=resume['checkpoint_path']
    if resume['start_step']:
        env.update(RLVR_RESUME_PRODUCER_PLAN_SHA256=resume.get('producer_plan_sha256',context['_production_plan_sha256']),
            RLVR_RESUME_MARKER_URI=resume['marker_uri'],
            RLVR_RESUME_MARKER_GENERATION=str(resume['marker_generation']),
            RLVR_RESUME_MARKER_SHA256=resume['marker_sha256'],
            RLVR_RESUME_ALLOWED_PRODUCERS=json.dumps(resume['allowed_producer_run_ids'],separators=(',',':')))
    env['RLVR_HF_RECEIPT']=run_root+'/hf-public-model.json'
    unit=f'jobman-rlvr-worker-{run_id}-{index}'
    properties=' '.join('--setenv='+shlex.quote(k+'='+v) for k,v in env.items())
    command=(f'sudo -n systemd-run --collect --uid=rebecca --unit={shlex.quote(unit)} --property=Type=exec --property=UMask=0077 --property=LimitNOFILE=1048576 --property=LimitMEMLOCK=infinity '
             f'{properties} {shlex.quote(repo+"/posttraining/rlvr/launch_full_mixture.sh")} train')
    ssh(resource,index,command,remaining)
    return index


def run(phase,context_path):
    context,config=valid_context(context_path,allow_pending=phase=='prepare')
    if phase=='prepare':function=lambda index:prepare_worker(context,config,index)
    else:
        coordinator=coordinator_ip(context['resource'],min(30,max(1,int(context['deadline']-time.time()))))+':'+str(config['coordinator_port'])
        function=lambda index:launch_worker(context,config,index,coordinator)
    workers=topology(context['resource'])['worker_count']
    with ThreadPoolExecutor(max_workers=workers) as pool:
        completed=list(pool.map(function,range(workers)))
    if sorted(completed)!=list(range(workers)):raise RuntimeError('not all topology workers completed the bounded phase')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--phase',choices=('prepare','launch'),required=True)
    parser.add_argument('--context',type=Path,required=True);args=parser.parse_args(argv)
    run(args.phase,args.context);return 0


if __name__=='__main__':raise SystemExit(main())
