"""Gated East5 RLVR integration with exact fresh and Spot-resume launches.

The root plan is not launch authorization by itself. Its production_validation
must reference an immutable receipt covering the exact plan (excluding that
field), source archive, config and controller launcher. The launcher contract
is documented by REQUIRED_CHECKS below and is intentionally unsatisfied today.
No TPU lifecycle operations or Cloud Storage payload clients exist here.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

from jobman.board import build_snapshot, load_registry
from jobman.database import Database
from jobman.external import ExternalRuns
from jobman.board_observations import begin_worker_observation, publish_worker_observations
import inference_worker as common
import shared_inference_controller as shared
import rlvr_validation_controller as hardware_validation
from rlvr_controller_launcher import topology, regional_policy

from rlvr_controller_launcher import (partition_workers, partition_node, physical_worker,
    partition_command, claim_placement)

HERE = Path(__file__).resolve().parent
PLAN = HERE / 'rlvr-posttraining88k-plan.json'
EXPERIMENT = 'posttraining88k-rlvr-grpo-20260905'
EUROPE_EXPERIMENT = 'olmo3-base-posttraining98k-rlvr-europe-v6e32-20260907'
EUROPE_PLAN = HERE / 'rlvr-posttraining98k-europe-v6e32-plan.json'
EXPERIMENT_PLANS = {EXPERIMENT: PLAN, EUROPE_EXPERIMENT: EUROPE_PLAN}
EUROPE_ADAPTER = 'posttraining98k-rlvr-europe-v6e32'
# Explicit controller-local index; never discover plans by scanning storage.
REPLICA_INDEX = HERE / 'rlvr-replicas-20260908.json'
if REPLICA_INDEX.is_file():
    for eid, path in json.loads(REPLICA_INDEX.read_text()).items():
        if not re.fullmatch(r'olmo3-rlvr-replica-20260908-[0-9]{2}', eid):
            raise ValueError('Invalid authorized RLVR replica identity')
        EXPERIMENT_PLANS[eid] = Path(path)



def plan_path_for(experiment_id):
    if experiment_id not in EXPERIMENT_PLANS:
        raise Blocked('Unknown RLVR experiment')
    return EXPERIMENT_PLANS[experiment_id]

SHARD = 'full-mixture-seed0'
ADAPTER = 'posttraining88k-rlvr-east5-v6e32'
CONTRACT = 'rlvr-east5-v6e32-controller-v1'
BASE_MODEL = 'allenai/Olmo-3-1025-7B'
BASE_REVISION = 'a81bae42db3975be1671e27b9c9a56da1a9f980f'
FINAL_REPO = 'dureduck/Olmo-3-7B-PostTraining9.8K-RLVR-GRPO'
TOKENIZER_MODEL = 'allenai/Olmo-3-7B-Think-SFT'
TOKENIZER_REVISION = '6ff857587e040d6d523a3d5f3a56e918f5401d66'
DATASET_MODEL = 'dureduck/PostTraining9.8k'
DATASET_REVISION = 'e714a7fec65d4548650cffe42fc5177fd266684f'
ACTIVE = {'LAUNCHING', 'RUNNING', 'UNKNOWN'}
REMOTE = '/home/rebecca/four-experiments-20260905/rlvr'
REQUIRED_CHECKS = {
    'full-mixture-9888-no-padding-1236-updates',
    'optimizer-reference-end-state-exact-resume',
    'eight-host-distributed-runtime',
    'direct-hf-downloads-to-tpu-local-disk',
    'east5-gcs-bucket-metadata-before-any-payload-access',
    'no-cross-region-gcs-or-controller-payload-relay',
    'all-host-device-lock-before-runtime-mutation',
    'shared-olmo-runtime-preparation-lock-interoperability',
    'JOBMAN_RLVR_RUN_ID-inherited-by-all-descendants',
    'training-processes-use-ssh-user',
    'launch-deadline-enforced-by-every-remote-launcher',
    'prepare-never-starts-training',
    'identity-bound-atomic-progress-v1',
}


class Blocked(RuntimeError):
    pass


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':')).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_exact(path, limit=8 * 1024 * 1024):
    path = common.local(Path(path))
    with path.open('rb') as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise Blocked('Exact local artifact exceeds its size limit')
    return data


def verified_artifact(spec, *, limit=64 * 1024 * 1024):
    if not isinstance(spec, dict) or not re.fullmatch('[0-9a-f]{64}', str(spec.get('sha256', ''))):
        raise Blocked('Artifact requires an exact SHA256')
    path = Path(spec['path'])
    if not path.is_absolute():
        raise Blocked('Artifact path must be absolute and TPU/controller local')
    data = read_exact(path, limit)
    if sha(data) != spec['sha256']:
        raise Blocked('Validated artifact checksum changed')
    return data


def base_plan(path=PLAN):
    """Verify the immutable scientific plan without authorizing production.

    This gate is deliberately usable by the hardware-validation controller.
    A successful return proves what must be validated, not that training may
    start; only :func:`validated_plan` confers production authorization.
    """
    try:
        raw = read_exact(path)
        plan = json.loads(raw)
        spec=topology(plan)
        if (plan.get('experiment_id') not in EXPERIMENT_PLANS or plan.get('project') != 'vision-mix'):
            raise Blocked('Plan experiment/project/region/topology mismatch')
        for experiment_id, registered_path in EXPERIMENT_PLANS.items():
            if Path(path).resolve() == registered_path.resolve() and plan['experiment_id'] != experiment_id:
                raise Blocked('Registered plan path belongs to a different experiment')
        if plan['experiment_id'] == EUROPE_EXPERIMENT and (
                plan.get('zone') not in {'europe-west4-a', 'us-east5-b'} or plan.get('accelerator') != 'v6e-32'
                or not plan.get('durability', {}).get('regional_checkpoint_prefix', '').startswith(
                    'gs://' + regional_policy(plan)['bucket'] + '/afterpretraining/rlvr/')):
            raise Blocked('The v6e experiment requires exact supported topology and a region-local checkpoint bucket')
        deployment = plan['deployment']
        if deployment.get('contract') != spec['contract']:
            raise Blocked('Controller launcher contract is absent')
        for key, low, high in (('preparation_deadline_seconds', 60, 7200),
                               ('launch_barrier_seconds', 30, 300)):
            if type(deployment.get(key)) is not int or not low <= deployment[key] <= high:
                raise Blocked('Validated bounded preparation/launch deadlines are required')
        artifacts = {name: verified_artifact(deployment[name])
                     for name in ('source', 'config', 'controller_launcher')}
        starting_model = plan['starting_model']
        if starting_model != {
                'repo_id': BASE_MODEL, 'revision': BASE_REVISION,
                'tokenizer_repo_id': TOKENIZER_MODEL,
                'tokenizer_revision': TOKENIZER_REVISION}:
            raise Blocked('Starting weights must be the exact pinned OLMo 3 Base commit and tokenizer')
        dataset = plan['dataset']
        if (dataset.get('repo_id') != DATASET_MODEL
                or dataset.get('revision') != DATASET_REVISION):
            raise Blocked('Dataset must be the exact pinned PostTraining9.8k commit')
        schedule = plan['training_schedule']
        from rlvr_controller_launcher import validate_recipe,RLZERO_NAME
        config=json.loads(artifacts['config'])
        rlzero=validate_recipe(config)
        if (plan.get('requested_recipe',{}).get('name')==RLZERO_NAME) != rlzero:
            raise Blocked('Plan and runtime recipe differ')
        expected=dict(unique_rows=9888,scheduled_rows=64000 if rlzero else 9888,
                      global_prompt_batch=32 if rlzero else 8,optimizer_updates=2000 if rlzero else 1236)
        if any(schedule.get(k)!=v for k,v in expected.items()):
            raise Blocked('Full-mixture production schedule mismatch')
        if rlzero and (schedule.get('prompt_cap')!=2048 or config.get('mesh')!=[4,2,1,2,2]):
            raise Blocked('RL-Zero requires exact v6e-32 context and mesh')
        return plan, raw, artifacts
    except Blocked:
        raise
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
        raise Blocked('Validated production plan/artifacts are missing or malformed: ' + str(exc)) from exc


def validated_plan(path=PLAN):
    plan, raw, artifacts = base_plan(path)
    validation = plan.get('production_validation') or {}
    if validation.get('status') != 'COMPLETE':
        raise Blocked('Production validation is not COMPLETE; full-mixture and exact optimizer-state resume validation are required.')
    try:
        payload = {k: v for k, v in plan.items() if k != 'production_validation'}
        digest = sha(canonical(payload))
        receipt = json.loads(verified_artifact(validation['receipt']))
        required_checks=REQUIRED_CHECKS
        if plan.get("requested_recipe",{}).get("name")=="olmo3-7b-rlzero-math-reference":
            from rlvr_controller_launcher import RLZERO_CHECK
            required_checks=(required_checks-{'full-mixture-9888-no-padding-1236-updates'})|{RLZERO_CHECK}
        if plan['zone'] == 'asia-northeast1-b':
            required_checks=(required_checks-{'east5-gcs-bucket-metadata-before-any-payload-access'})|{'asia-northeast1-gcs-bucket-metadata-before-any-payload-access'}
        if plan['zone'] == 'europe-west4-a':
            required_checks=(required_checks-{'east5-gcs-bucket-metadata-before-any-payload-access'})|{'europe-west4-gcs-bucket-metadata-before-any-payload-access'}
        if plan['accelerator']=='v5p-128':
            required_checks=(REQUIRED_CHECKS-{'eight-host-distributed-runtime'})|{'sixteen-host-distributed-runtime'}
        if (receipt.get('status') != 'COMPLETE' or receipt.get('contract') != topology(plan)['contract']
                or receipt.get('plan_sha256') != digest
                or receipt.get('artifact_sha256') != {name: sha(data) for name, data in artifacts.items()}
                or not required_checks <= set(receipt.get('passed_checks', []))):
            raise Blocked('Independent production validation receipt does not cover this exact plan/contract')
        return plan, raw, artifacts
    except Blocked:
        raise
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        raise Blocked('Validated production plan/artifacts are missing or malformed: ' + str(exc)) from exc


def capability(resource):
    try:spec=topology(resource)
    except RuntimeError as exc:return None,str(exc)
    if resource.get('project') != 'vision-mix':
        return None, 'RLVR is restricted to vision-mix; capacity is preserved.'
    try:
        # A valid base plan authorizes only the hardware-validation adapter.
        # ``tick`` still requires ``validated_plan`` before it may create a
        # production ExternalRun claim or start training.
        plan, _, _ = base_plan(plan_path_for(resource.get('experiment_id', EXPERIMENT)))
        if (resource['resource_id'] != plan['reserved_resource_id']
                or resource['zone']!=plan['zone'] or resource['accelerator']!=plan['accelerator']):
            raise Blocked('This TPU is not the explicitly reserved RLVR resource')
    except Blocked as exc:
        return None, str(exc)
    if plan['experiment_id'] == EUROPE_EXPERIMENT:
        return EUROPE_ADAPTER, None
    return 'posttraining88k-rlvr-east5-'+resource['accelerator'].replace('-',''), None


def create_once(path, data, *, allow_existing=True):
    path = common.local(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        with path.open('xb') as stream:
            os.chmod(path, 0o600)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        if not allow_existing or path.read_bytes() != data:
            raise Blocked('Immutable launch context changed')
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


# Reuse the exact PID/startticks/boot + rigorous device-owner protocol. This
# reads /proc and deterministic local paths only, never bucket directories.
PROBE = shared.PROBE.replace('JOBMAN_SHARED_RUN_ID', 'JOBMAN_RLVR_RUN_ID').replace(
    "except (OSError,UnicodeError):continue", "except (OSError,UnicodeError):continue")
PROBE = PROBE.replace("  env=(p/'environ')", "  if p.stat().st_uid != os.getuid():continue\n  env=(p/'environ')")
PROGRESS = r'''
progress=None
completion=None
hf_final=None
if run_id:
 path=Path('/home/rebecca/four-experiments-20260905/rlvr')/run_id/'progress.json'
 if path.exists():
  assert subprocess.check_output(['findmnt','-T',str(path),'-n','-o','FSTYPE'],text=True).strip() in {'ext4','xfs','btrfs'}
  assert not path.is_symlink() and path.stat().st_size<65536
  value=json.loads(path.read_text())
  if (value.get('run_id')==run_id and value.get('boot_id')==boot_id
      and type(value.get('optimizer_updates')) is int and 0<=value['optimizer_updates']<=q.get('total_steps',1236)
      and type(value.get('observed_at')) in (float,int) and 0<=time.time()-value['observed_at']<120
      and any(p['pid']==value.get('pid') and p['start_ticks']==value.get('pid_start_ticks') for p in processes)):
   progress=value
 complete_path=Path('/home/rebecca/four-experiments-20260905/rlvr')/run_id/'worker-complete.json'
 if complete_path.exists():
  assert subprocess.check_output(['findmnt','-T',str(complete_path),'-n','-o','FSTYPE'],text=True).strip() in {'ext4','xfs','btrfs'}
  assert not complete_path.is_symlink() and complete_path.stat().st_size<65536
  value=json.loads(complete_path.read_text())
  if (value.get('status')=='COMPLETE' and value.get('run_id')==run_id
      and value.get('process_index')==q.get('worker_index') and value.get('boot_id')==boot_id
      and value.get('optimizer_updates')==q.get('total_steps',1236)
      and str(value.get('checkpoint_path','')).rstrip('/').endswith('/run-'+str(q.get('total_steps',1236)))):
   completion=value
 if q.get('worker_index')==0:
  hf_path=Path('/home/rebecca/posttraining8k-rlvr-production-'+run_id)/'hf-public-model.json'
  if hf_path.exists():
   assert subprocess.check_output(['findmnt','-T',str(hf_path),'-n','-o','FSTYPE'],text=True).strip() in {'ext4','xfs','btrfs'}
   assert not hf_path.is_symlink() and hf_path.stat().st_size<65536
   value=json.loads(hf_path.read_text())
   if (value.get('status')=='COMPLETE' and value.get('private') is (q['zone']=='europe-west4-a')
       and value.get('optimizer_updates')==q.get('total_steps',1236) and value.get('zone')==q['zone']
       and str(value.get('checkpoint_path','')).rstrip('/').endswith('/run-'+str(q.get('total_steps',1236)))):
    hf_final=value
'''
PROBE = PROBE.replace("print('SHARED_PROBE='", PROGRESS + "\nprint('RLVR_PROBE='").replace(
    'files=files)))', 'files=files,progress=progress,completion=completion,hf_final=hf_final)))')

RECOVERY_SELECTOR = r'''
import hashlib,json,re,time,urllib.request
from google.api_core.exceptions import NotFound
from google.cloud import storage
q=REQUEST
request=urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'})
with urllib.request.urlopen(request,timeout=10) as response:zone=response.read().decode().rsplit('/',1)[-1]
if zone!=q['zone'] or zone not in {'us-east5-a','us-east5-b','europe-west4-a','asia-northeast1-b'}:raise RuntimeError('recovery selector is not on the exact supported TPU')
base=q['checkpoint_dir'].rstrip('/');bucket_name,prefix=base[5:].split('/',1)
bucket=storage.Client(project='vision-mix').get_bucket(bucket_name)
if bucket.location.lower()!=zone.rsplit('-',1)[0]:raise RuntimeError('recovery checkpoint bucket is not in the TPU region')
if zone=='europe-west4-a' and bucket_name!='rebecca_europe_west4':raise RuntimeError('unexpected Europe checkpoint bucket')
selected=None
for step in q['candidates']:
 present=[]
 for producer in q['allowed_producer_run_ids']:
  attempt=prefix+'/attempts/'+producer
  name=attempt+'/jobman-checkpoint-receipts/run-'+str(step)+'.json';blob=bucket.blob(name)
  try:blob.reload()
  except NotFound:continue
  generation=blob.generation;raw=blob.download_as_bytes(if_generation_match=generation);value=json.loads(raw)
  checkpoint=base+'/attempts/'+producer+'/run-'+str(step);marker='gs://'+bucket_name+'/'+name
  if (value.get('version')!=1 or value.get('status')!='COMPLETE'
      or value.get('plan_sha256')!=q.get('producer_plan_sha256_by_run',{}).get(producer,q['plan_sha256']) or value.get('optimizer_updates')!=step
      or value.get('checkpoint_path')!=checkpoint or value.get('marker_uri')!=marker
      or value.get('producer_run_id')!=producer):
   raise RuntimeError('newest present checkpoint marker is ambiguous or invalid')
  present.append(dict(mode='resume',start_step=step,checkpoint_path=checkpoint,marker_uri=marker,
   marker_generation=int(generation),marker_sha256=hashlib.sha256(raw).hexdigest(),
   producer_run_id=producer,producer_plan_sha256=q.get('producer_plan_sha256_by_run',{}).get(producer,q['plan_sha256']),previous_run_id=q['previous_run_id'],
   allowed_producer_run_ids=q['allowed_producer_run_ids'],
   last_trustworthy_progress=q['last_trustworthy_progress'],selected_at=time.time()))
 if len(present)>1:raise RuntimeError('multiple LOST ancestors published the same cadence checkpoint')
 if present:selected=present[0];break
if selected is None:raise RuntimeError('no completed cadence checkpoint at or below trustworthy progress')
print('RLVR_RECOVERY='+json.dumps(selected,sort_keys=True,separators=(',',':')))
'''


class Adapter(shared.Adapter):
    def __init__(self, database, *, experiment_id=EXPERIMENT, plan_path=None):
        self.experiment_id = experiment_id
        self.plan_path = Path(plan_path) if plan_path else plan_path_for(experiment_id)
        self.db = database
        self.root = common.local(database.root / 'rlvr-controller')

    def ssh(self, resource, index, command, timeout=120):
        return super().ssh(resource, physical_worker(resource,index),
                           partition_command(resource,index,command),timeout=timeout)

    def total_steps(self):
        if not hasattr(self,"_total_steps"):
            plan,_,_=base_plan(self.plan_path)
            self._total_steps=plan["training_schedule"]["optimizer_updates"]
        return self._total_steps

    def run_dir(self, run):
        return common.local(self.root / 'runs' / run['run_id'])

    def _cloud(self, resource):
        """Exact RLVR topology probe; do not widen shared inference support."""
        spec=topology(resource)
        identity=self.db.resource_observation_identity(resource['resource_id'])
        expected=dict(project='vision-mix',tpu_name=resource['tpu_name'],
                      zone=resource['zone'],accelerator=resource['accelerator'])
        if identity is None or any(identity.get(key)!=value for key,value in expected.items()):
            raise Blocked('Cloud observation identity differs from the exact RLVR resource')
        identity=dict(identity);observed_at=time.time()
        result=subprocess.run(['gcloud','compute','tpus','tpu-vm','describe',resource['tpu_name'],
            '--project=vision-mix','--zone='+resource['zone'],'--format=json'],
            capture_output=True,text=True,timeout=40)
        node=f'projects/vision-mix/locations/{resource["zone"]}/nodes/{resource["tpu_name"]}'
        if result.returncode:
            if ('(gcloud.compute.tpus.tpu-vm.describe) NOT_FOUND:' in result.stderr
                    and re.search(re.escape(node)+r'(?:[^a-zA-Z0-9-]|$)',result.stderr)):
                self.record_cloud(resource,identity,'NOT_FOUND',observed_at)
                return dict(state='NOT_FOUND')
            raise Blocked('RLVR cloud observation uncertain: '+result.stderr[-700:])
        info=json.loads(result.stdout)
        if (info.get('name')!=node or info.get('acceleratorType')!=resource['accelerator']
                or (info.get('state')=='READY' and len(info.get('networkEndpoints',[]))!=(16 if partition_workers(resource) else spec['worker_count']))):
            raise Blocked('Fresh cloud topology differs from exact RLVR identity')
        info=partition_node(resource,info)
        self.record_cloud(resource,identity,info['state'],observed_at)
        return info

    def record_progress(self,run,progress,plan_sha256):
        if (type(progress.get('completed')) is not int or not 0<=progress['completed']<=self.total_steps()
                or type(progress.get('observed_at')) not in (float,int)):
            raise Blocked('invalid fresh progress evidence')
        path=self.run_dir(run)/'last-trustworthy-progress.json'
        previous=json.loads(read_exact(path)) if path.exists() else None
        if previous and previous['completed']>progress['completed']:return previous
        value=dict(run_id=run['run_id'],plan_sha256=plan_sha256,completed=progress['completed'],
                   observed_at=progress['observed_at'])
        shared.atomic(path,value);return value

    def last_progress(self,run,plan_sha256):
        path=self.run_dir(run)/'last-trustworthy-progress.json'
        if not path.exists():raise Blocked('LOST attempt has no trustworthy progress record')
        value=json.loads(read_exact(path))
        if (value.get('run_id')!=run['run_id'] or value.get('plan_sha256')!=plan_sha256
                or type(value.get('completed')) is not int or not 0<value['completed']<=self.total_steps()
                or type(value.get('observed_at')) not in (float,int)):
            raise Blocked('LOST attempt progress identity is invalid')
        return value

    def handoff_for_partition(self,resource,run,target_layout_sha256):
        """Quiesce this RLVR owner only after verifying a durable full-state marker."""
        self.guard(resource,run)
        observation=self.observe(resource,run)
        if observation['state']!='RUNNING' or not observation.get('progress'):
            raise Blocked('RLVR handoff requires positively running optimizer progress')
        plan,_,artifacts=validated_plan(self.run_dir(run)/'plan.json')
        plan_sha=sha(canonical({k:v for k,v in plan.items() if k!='production_validation'}))
        config=json.loads(artifacts['config'])
        self.record_progress(run,observation['progress'],plan_sha)
        progress=observation['progress']['completed']
        pending=dict(previous_run_id=run['run_id'],last_trustworthy_progress=progress,
                     allowed_producer_run_ids=[run['run_id']])
        python=f"/home/rebecca/posttraining8k-rlvr-bootstrap-{config['source_sha256']}-0/venv/bin/python"
        resume=self.select_recovery_checkpoint(resource,pending,config['checkpoint_dir'],plan_sha,python)
        if resume.get('start_step',0)<25:
            raise Blocked('RLVR handoff requires a completed durable full-state checkpoint')
        intent=self.run_dir(run)/'partition-handoff.json'
        create_once(intent,canonical(dict(run_id=run['run_id'],resume=resume,
                                         producer_plan_sha256=plan_sha,target_layout_sha256=target_layout_sha256)))
        def stop(item):
            index,report=item
            boot=report.get('boot_id')
            if not isinstance(boot,str) or not re.fullmatch(r'[0-9a-f-]{36}',boot):
                raise Blocked('RLVR handoff lacks exact worker boot identity')
            unit=f"jobman-rlvr-worker-{run['run_id']}-{index}.service"
            command=('test "$(cat /proc/sys/kernel/random/boot_id)" = '+shlex.quote(boot)
                     +' && sudo -n systemctl stop --no-block '+shlex.quote(unit))
            self.ssh(resource,index,command,timeout=45)
        with ThreadPoolExecutor(max_workers=topology(resource)['worker_count']) as pool:
            list(pool.map(stop,enumerate(observation['reports'])))
        return dict(status='HANDOFF_STOP_REQUESTED',experiment_id=self.experiment_id,optimizer_step=resume['start_step'])

    def select_recovery_checkpoint(self,resource,pending,checkpoint_dir,plan_sha256,python):
        high=min(pending['last_trustworthy_progress'],self.total_steps()-1)
        candidates=list(range((high//25)*25,0,-25))
        if not candidates:raise Blocked('No completed cadence checkpoint can precede the LOST progress')
        request=dict(zone=resource['zone'],checkpoint_dir=checkpoint_dir,plan_sha256=pending.get('producer_plan_sha256',plan_sha256),candidates=candidates,
            producer_plan_sha256_by_run=pending.get('producer_plan_sha256_by_run',{}),
            previous_run_id=pending['previous_run_id'],last_trustworthy_progress=pending['last_trustworthy_progress'],
            allowed_producer_run_ids=pending['allowed_producer_run_ids'])
        source='REQUEST='+repr(request)+'\n'+RECOVERY_SELECTOR
        output=self.ssh(resource,0,shlex.quote(python)+' -c '+shlex.quote(source))
        try:
            selected=json.loads(next(line.split('=',1)[1] for line in output.splitlines() if line.startswith('RLVR_RECOVERY=')))
            selected.setdefault('producer_plan_sha256',pending.get('producer_plan_sha256',plan_sha256))
            return selected
        except (StopIteration,ValueError,KeyError,TypeError) as exc:
            raise Blocked('Exact TPU-side checkpoint selection did not return a valid receipt') from exc

    def probe_worker(self, resource, index, run=None):
        board_identity = begin_worker_observation(self.db, resource,
            workers_expected=16 if partition_workers(resource) else topology(resource)["worker_count"], indexes=[physical_worker(resource,index)])
        expected = []
        if run:
            saved = self.run_dir(run) / f'identity-{index}.json'
            if saved.exists():
                expected = json.loads(read_exact(saved))
        request = dict(zone=resource['zone'], family='vfio', chips=4,worker_index=index,total_steps=self.total_steps(),
                       run_id=run['run_id'] if run else None, files={}, expected_identities=expected)
        source = 'REQUEST=' + repr(request) + '\n' + inspect.getsource(common.device_pids) + '\n' + PROBE
        output = self.ssh(resource, index, 'python3 -c ' + shlex.quote(source))
        result = json.loads(next(line.split('=', 1)[1] for line in output.splitlines()
                                 if line.startswith('RLVR_PROBE=')))
        if not 0 <= time.time() - result['observed_at'] < 120:
            raise Blocked('Worker observation is stale or future-dated')
        if run and result['processes']:
            identities = [dict(pid=p['pid'], pid_start_ticks=p['start_ticks'], boot_id=result['boot_id'])
                          for p in result['processes']]
            # Mutable latest observation metadata, never an authorization to
            # replace work. Positive loss still requires exact fresh proofs.
            shared.atomic(self.run_dir(run) / f'identity-{index}.json', identities)
        publish_worker_observations(self.db, resource["resource_id"], board_identity,
            workers_expected=16 if partition_workers(resource) else topology(resource)["worker_count"], workers=[dict(result, index=physical_worker(resource,index))])
        return result

    def stage_state(self, run):
        result = subprocess.run(['systemctl', '--user', 'show', 'jobman-rlvr-' + run['run_id'],
            '--property=ActiveState', '--value'], capture_output=True, text=True, timeout=15)
        if result.returncode:
            return 'UNKNOWN'
        return 'ABSENT' if result.stdout.strip() in {'inactive', 'failed'} else 'ACTIVE'

    def observe(self, resource, run=None):
        spec=topology(resource);workers=spec['worker_count']
        if resource.get('project') != 'vision-mix':
            raise Blocked('RLVR observation is restricted to the validated East5 topology')
        info = self.cloud(resource)
        if info['state'] == 'NOT_FOUND':
            state = 'ABSENT' if not run or self.stage_state(run) == 'ABSENT' else 'UNKNOWN'
            return dict(state=state, reports=[], observed_at=time.time(), progress=None)
        if (info['state'] != 'READY' or info.get('health') != 'HEALTHY'
                or info.get('acceleratorType',resource['accelerator'])!=resource['accelerator']
                or len(info.get('networkEndpoints', [])) != workers):
            return dict(state='UNKNOWN', reports=[], observed_at=time.time(), progress=None)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            reports = list(pool.map(lambda index: self.probe_worker(resource, index, run), range(workers)))
        now = time.time()
        if any(not 0 <= now-r['observed_at'] < 120 for r in reports):
            raise Blocked('Eight-host observation barrier expired')
        if run and all(r.get('progress') for r in reports):
            selected=self.run_dir(run)/'resume-selected.json';requested=self.run_dir(run)/'resume-request.json'
            expected=(json.loads(read_exact(selected if selected.exists() else requested))
                      if selected.exists() or requested.exists()
                      else dict(mode='fresh',start_step=0,checkpoint_path=None))
            expected_identity=dict(start_step=expected.get('start_step',0),
                                   checkpoint_path=expected.get('checkpoint_path'))
            if any(r['progress'].get('resume')!=expected_identity for r in reports):
                raise Blocked('Worker progress does not match the claim-bound resume checkpoint')
        elif run:
            selected=self.run_dir(run)/'resume-selected.json';requested=self.run_dir(run)/'resume-request.json'
            expected=(json.loads(read_exact(selected if selected.exists() else requested))
                      if selected.exists() or requested.exists()
                      else dict(mode='fresh',start_step=0,checkpoint_path=None))
            expected_identity=dict(start_step=expected.get('start_step',0),
                                   checkpoint_path=expected.get('checkpoint_path'))
        if run and any(r.get('completion') and r['completion'].get('resume')!=expected_identity for r in reports):
            raise Blocked('Worker completion does not match the claim-bound resume checkpoint')
        state = 'UNKNOWN'
        if (run and all(r.get('completion') for r in reports)
                and reports[0].get('hf_final') and all(not r['processes'] for r in reports)):
            plan,_,_=validated_plan(self.plan_path)
            plan_sha=sha(canonical({k:v for k,v in plan.items() if k!='production_validation'}))
            final=reports[0]['hf_final']
            if (final.get('repo_id')!=plan['durability']['public_final_model_repo'] or final.get('plan_sha256')!=plan_sha
                    or final.get('resume')!=expected_identity
                    or not re.fullmatch(r'[0-9a-f]{40}',str(final.get('revision','')))):
                raise Blocked('Public Hugging Face receipt does not match the exact plan/resume identity')
            state='SUCCEEDED'
        elif all(r['assigned_work_active'] is True and r['processes'] for r in reports):
            state = 'RUNNING' if run else 'UNKNOWN'
        elif all(r['idle'] is True and r['device_pids'] == [] and not r['processes'] for r in reports):
            if not run or self.stage_state(run) == 'ABSENT':
                state = 'ABSENT'
        progress = None
        if state == 'SUCCEEDED':
            progress=dict(completed=self.total_steps(),total=self.total_steps(),observed_at=min(r['completion']['completed_at'] for r in reports))
        elif state == 'RUNNING' and all(r.get('progress') for r in reports):
            progress = dict(completed=min(r['progress']['optimizer_updates'] for r in reports), total=self.total_steps(),
                            observed_at=min(r['progress']['observed_at'] for r in reports))
        return dict(state=state, reports=reports, observed_at=min(r['observed_at'] for r in reports), progress=progress)

    def guard(self, resource, run=None):
        _, targets = inventory(self.db, experiment_id=self.experiment_id)
        current = targets.get(resource['resource_id'])
        if current is not None and current.get('partition') != resource.get('partition'):
            raise Blocked('RLVR partition assignment changed')
        keys = ('tpu_name', 'zone', 'project', 'accelerator')
        if current is None or any(current.get(k) != resource.get(k) for k in keys):
            raise Blocked('RLVR assignment or exact TPU identity changed')
        if not current.get('capacity_hold') or current.get('job_status') != 'RUNNING':
            raise Blocked('The reserved capacity hold is not RUNNING')
        identity = self.db.resource_observation_identity(resource['resource_id'])
        if identity is None or any(identity.get(k) != resource.get(k) for k in keys):
            raise Blocked('RLVR queue/resource identity changed')
        if run:
            matching = [r for r in ExternalRuns(self.db).rows(self.experiment_id)
                        if r['run_id'] == run['run_id'] and r['state'] in ACTIVE]
            if (not matching or any(matching[0][key] != resource[key]
                                    for key in ('resource_id', 'tpu_name', 'zone'))
                    or matching[0]['shard_id'] != SHARD):
                raise Blocked('RLVR external ownership changed')
        return identity

    def launch(self, resource, run, plan_path=None):
        self.guard(resource, run)
        plan, raw, artifacts = validated_plan(plan_path or self.plan_path)
        if plan['experiment_id'] != self.experiment_id:
            raise Blocked('Launch plan belongs to another experiment')
        if plan['reserved_resource_id'] != resource['resource_id']:
            raise Blocked('Validated plan targets a different reserved resource')
        directory = self.run_dir(run)
        create_once(directory / 'plan.json', raw)
        paths = {}
        for name, data in artifacts.items():
            path = directory / (name + '-' + sha(data))
            create_once(path, data)
            paths[name] = str(path)
        request_path=directory/'resume-request.json'
        resume=(run.get('_resume') or (json.loads(read_exact(request_path)) if request_path.exists()
                                      else dict(mode='fresh',start_step=0,checkpoint_path=None)))
        public_run={key:value for key,value in run.items() if not key.startswith('_')}
        context = dict(resource=resource, run=public_run, artifacts=paths, plan_sha256=sha(raw),resume=resume,
                       deadline=int(time.time()) + plan['deployment']['preparation_deadline_seconds'],
                       launch_barrier_seconds=plan['deployment']['launch_barrier_seconds'], contract=topology(plan)['contract'])
        create_once(directory / 'context.json', canonical(context))
        subprocess.run(['systemd-run','--collect','--user', '--unit=jobman-rlvr-' + run['run_id'],
            '--property=Type=exec', '--property=UMask=0077',
            '--property=StandardOutput=append:' + str(directory / 'stage.log'),
            '--property=StandardError=append:' + str(directory / 'stage.log'),
            sys.executable, str(Path(__file__)), '--stage', str(directory / 'context.json'),
            '--state-root', str(self.db.root)], check=True, capture_output=True, text=True, timeout=30)


def inventory(database, *, experiment_id=EXPERIMENT):
    from sft_assignment_policy import effective_assignments
    snapshot = build_snapshot(database, load_registry(database.root / 'control-board.yaml'))
    experiment = next((e for e in snapshot['experiments'] if e['experiment_id'] == experiment_id), None)
    if not experiment or experiment['lifecycle'] != 'ACTIVE':
        return experiment, {}
    holds = {j['job_id'] for e in snapshot['experiments'] for j in e['jobs'] if j['role'] == 'CAPACITY_REQUEST'}
    queues = {q['name']: q for q in snapshot['queues']}
    overrides = effective_assignments(database)
    resources = {r['resource_id']: r for r in experiment['assigned_resources']
                 if overrides.get(r['resource_id'], experiment_id) == experiment_id}
    resources.update({r['resource_id']: r for r in snapshot.get('resources', [])
                      if overrides.get(r['resource_id']) == experiment_id})
    result = {rid: dict(r, experiment_id=experiment_id,
        project=queues[r['queue']]['project'], capacity_hold=r.get('job_id') in holds)
        for rid, r in resources.items()}
    from olmo_v6e64_partitions import overlay_inventory
    return experiment, overlay_inventory(database,snapshot,result,experiment_id=experiment_id)


def validation_unit_state(unit):
    result = subprocess.run(['systemctl', '--user', 'show', unit,
        '--property=ActiveState', '--value'], capture_output=True, text=True, timeout=15)
    if result.returncode:
        return 'UNKNOWN'
    return result.stdout.strip().upper() or 'UNKNOWN'


def validation_tick(database, target, adapter, *, launch, experiment_id=EXPERIMENT):
    """Start hardware validation once for one exact TPU boot incarnation."""
    plan, raw, artifacts = base_plan(plan_path_for(experiment_id))
    if plan.get('production_validation') is not None:
        raise Blocked('Existing production_validation is incomplete or invalid; refusing to replace it')
    if target['resource_id'] != plan['reserved_resource_id'] or target['tpu_name'] != plan.get('tpu_name'):
        raise Blocked('Hardware validation is restricted to the exact reserved TPU identity')
    from olmo_v6e64_partitions import training_rows
    if any(run['state'] in ACTIVE for run in training_rows(ExternalRuns(database),experiment_id)):
        raise Blocked('An RLVR production claim already exists; hardware validation cannot overlap it')
    adapter.guard(target)
    observation = adapter.observe(target)
    workers=topology(target)['worker_count']
    if observation['state'] != 'ABSENT' or len(observation['reports']) != workers:
        raise Blocked('Fresh READY+HEALTHY and positive idleness of every topology host are required')
    boots = [report.get('boot_id') for report in observation['reports']]
    if (any(not isinstance(boot, str) for boot in boots) or len(set(boots)) != workers):
        raise Blocked('Distinct fresh boot identities for every topology worker are required')
    plan_sha = sha(canonical({key:value for key,value in plan.items()
                              if key != 'production_validation'}))
    artifact_sha = {name: sha(data) for name,data in artifacts.items()}
    incarnation = sha(canonical(dict(resource_id=target['resource_id'],
        tpu_name=target['tpu_name'], plan_sha256=plan_sha,
        artifact_sha256=artifact_sha, boot_ids=boots)))
    root = common.local(database.root / 'rlvr-hardware-validation')
    attempt = root / incarnation
    context_path = attempt / 'context.json'
    unit = 'jobman-rlvr-validation-' + incarnation[:24]
    if context_path.exists():
        state = validation_unit_state(unit)
        if state in {'ACTIVE', 'ACTIVATING', 'RELOADING'}:
            return dict(status='VALIDATING', reason=f'Exact {workers}-host hardware validation is running.',
                        observed_at=observation['observed_at'])
        raise Blocked('This exact TPU boot incarnation already has an incomplete or uncertain validation attempt; wait for a new incarnation')
    if not launch:
        return dict(status='ELIGIBLE_VALIDATION',
                    reason=f'All {workers} hosts are freshly healthy and idle; validation launch is disabled.',
                    observed_at=observation['observed_at'])
    created = time.time()
    context = dict(version=1, experiment_id=experiment_id, created_at=created,
        deadline=created+plan['deployment']['preparation_deadline_seconds'],
        plan_path=str(plan_path_for(experiment_id)), state_root=str(root), jobman_root=str(common.local(database.root)),
        hf_token_file='/home/rebecca/.cache/huggingface/token', resource={key:target[key]
            for key in ('resource_id','tpu_name','project','zone','accelerator')})
    context['resource']['experiment_id'] = experiment_id
    if target.get('partition'): context['resource']['partition']=target['partition']
    if target.get('partition'):
        placement=dict(claim_placement(target),purpose='hardware-validation',unit=unit)
        validation_shard='hardware-validation-'+incarnation
        database.register_experiment_shards(experiment_id,[validation_shard])
        lease=ExternalRuns(database).claim(experiment_id,validation_shard,target['resource_id'],
            expected_tpu_name=target['tpu_name'],placement=placement)
        context['validation_claim']=lease['run_id']
    create_once(context_path, canonical(context), allow_existing=False)
    log = attempt / 'controller.log'
    try:
        subprocess.run(['systemd-run','--collect','--user', '--unit='+unit,
            '--property=Type=exec', '--property=UMask=0077',
            '--property=StandardOutput=append:'+str(log),
            '--property=StandardError=append:'+str(log),
            sys.executable, str(Path(hardware_validation.__file__)), '--context', str(context_path)],
            check=True, capture_output=True, text=True, timeout=30)
    except Exception as exc:
        # The create-once context fences any transport ambiguity; do not launch
        # again on the same topology boot IDs.
        raise Blocked('Hardware-validation dispatch is uncertain: '+str(exc)[:800]) from exc
    return dict(status='VALIDATING',
                reason=f'Automatic full-mixture and exact optimizer-resume validation started on all {workers} hosts.',
                observed_at=observation['observed_at'])


def tick(database, *, launch=False, adapter=None, experiment_id=EXPERIMENT):
    adapter = adapter or Adapter(database, experiment_id=experiment_id)
    experiment, resources = inventory(database, experiment_id=experiment_id)
    if not experiment:
        return []
    store = ExternalRuns(database)
    from olmo_v6e64_partitions import reconcile_validation_leases
    reconcile_validation_leases(database,adapter)
    rows = []
    try:
        validated_plan(plan_path_for(experiment_id))
        needs_validation = False
    except Blocked:
        try:
            plan, _, _ = base_plan(plan_path_for(experiment_id))
            needs_validation = plan.get('production_validation') is None
        except Blocked:
            needs_validation = False
    if needs_validation:
        for rid, target in resources.items():
            try:
                name, reason = capability(target)
                if not name:
                    raise Blocked(reason)
                result = validation_tick(database, target, adapter, launch=launch, experiment_id=experiment_id)
                status, reason, seen = result['status'], result['reason'], result['observed_at']
            except Blocked as exc:
                status, reason, seen = 'BLOCKED_PRODUCTION_VALIDATION', str(exc), time.time()
            except Exception as exc:
                status, reason, seen = 'UNKNOWN', str(exc), time.time()
            rows.append(dict(resource_id=rid, tpu_name=target['tpu_name'], status=status,
                             reason=reason, observed_at=seen))
        return rows
    from olmo_v6e64_partitions import training_rows
    for run in [r for r in training_rows(store,experiment_id) if r['state'] in ACTIVE]:
        # Probe the claimed old name, never a replacement selected by the slot.
        try:
            # Read the attempt's immutable plan: a newly selected topology
            # must never rewrite the identity of an older active attempt.
            old_plan=json.loads(read_exact(adapter.run_dir(run)/'plan.json'))
            target = dict(resource_id=run['resource_id'], tpu_name=run['tpu_name'],
                          zone=run['zone'], project='vision-mix', accelerator=old_plan['accelerator'])
            if run.get('placement_json'):
                target.update(partition=json.loads(run['placement_json'])['partition'])
            observation = adapter.observe(target, run)
            detail = dict(run_id=run['run_id'], run_kind='rlvr-training',
                          phase='training' if observation['state'] == 'RUNNING' else 'unverified',
                          observation_time=observation['observed_at'], progress=observation['progress'],
                          assigned_work_active=observation['state'] == 'RUNNING',
                          workers=observation['reports'])
            output_uri=output_checksum=None
            if observation['state']=='SUCCEEDED':
                final=observation['reports'][0]['hf_final']
                output_uri=f"https://huggingface.co/{final['repo_id']}/tree/{final['revision']}"
                output_checksum=sha(canonical(final))
            store.observe(run['claim_token'], observation['state'], detail=json.dumps(detail),
                          output_uri=output_uri,output_checksum=output_checksum,
                          now=observation['observed_at'])
            if observation['state']=='RUNNING' and observation['progress']:
                plan,_,_=validated_plan(plan_path_for(experiment_id))
                plan_sha=sha(canonical({k:v for k,v in plan.items() if k!='production_validation'}))
                adapter.record_progress(run,observation['progress'],plan_sha)
            status, reason = observation['state'], 'Exact all-host process/device observation; completion requires a validated durable finalizer.'
            seen = observation['observed_at']
        except Exception as exc:
            store.observe(run['claim_token'], 'UNKNOWN', detail='RLVR observation uncertain: ' + str(exc)[:1200])
            status, reason, seen = 'UNKNOWN', str(exc), time.time()
        rows.append(dict(resource_id=run['resource_id'], tpu_name=run['tpu_name'],
                         status=status, reason=reason, observed_at=seen))
    for rid, target in resources.items():
        if any(row['resource_id'] == rid for row in rows):
            continue
        try:
            name, reason = capability(target)
            if not name:
                raise Blocked(reason)
            history = training_rows(store,experiment_id)
            if any(r['state'] in ACTIVE for r in history):
                raise Blocked('Another RLVR attempt still owns this shard; no duplicate training')
            adapter.guard(target)
            observation = adapter.observe(target)
            if observation['state'] != 'ABSENT' or len(observation['reports']) != topology(target)['worker_count']:
                raise Blocked('Fresh READY plus positive idleness of every topology host is required')
            if not launch:
                status, reason = 'ELIGIBLE', 'Validated plan and all topology hosts idle; launch disabled.'
            else:
                adapter.guard(target)
                if history:
                    plan,_,_=validated_plan(plan_path_for(experiment_id))
                    plan_sha=sha(canonical({k:v for k,v in plan.items() if k!='production_validation'}))
                    previous=history[-1]
                    if previous['state']!='LOST':raise Blocked('Only a positively LOST attempt can authorize recovery')
                    producer_plan,_,_=validated_plan(adapter.run_dir(previous)/'plan.json')
                    from olmo_v6e64_partitions import compatible_resume_plan
                    compatible_resume_plan(plan,producer_plan)
                    producer_sha=sha(canonical({k:v for k,v in producer_plan.items() if k!='production_validation'}))
                    progress=adapter.last_progress(previous,producer_sha)
                    producer_hashes={}
                    for ancestor in history:
                        if ancestor['state']!='LOST':continue
                        ancestor_plan,_,_=validated_plan(adapter.run_dir(ancestor)/'plan.json')
                        compatible_resume_plan(plan,ancestor_plan)
                        producer_hashes[ancestor['run_id']]=sha(canonical({k:v for k,v in ancestor_plan.items() if k!='production_validation'}))
                    resume=dict(producer_plan_sha256_by_run=producer_hashes,mode='recovery-pending',previous_run_id=previous['run_id'],producer_plan_sha256=producer_sha,
                                last_trustworthy_progress=progress['completed'],
                                allowed_producer_run_ids=[r['run_id'] for r in history if r['state']=='LOST'])
                else:resume=dict(mode='fresh',start_step=0,checkpoint_path=None)
                database.register_experiment_shards(experiment_id, [SHARD])
                run = store.claim(experiment_id, SHARD, rid, expected_tpu_name=target['tpu_name'],placement=claim_placement(target))
                create_once(adapter.run_dir(run)/'resume-request.json',canonical(resume),allow_existing=False)
                run=dict(run,_resume=resume)
                try:
                    adapter.launch(target, run)
                except Exception as exc:
                    store.observe(run['claim_token'], 'UNKNOWN', detail='RLVR stage launch uncertain: ' + str(exc)[:1200])
                    raise
                status, reason = 'PREPARING', 'Isolated controller preparation stage started; training is not yet confirmed.'
        except Blocked as exc:
            status, reason = 'BLOCKED_PRODUCTION_VALIDATION', str(exc)
        except Exception as exc:
            status, reason = 'UNKNOWN', str(exc)
        rows.append(dict(resource_id=rid, tpu_name=target['tpu_name'], status=status,
                         reason=reason, observed_at=time.time()))
    return rows


def stage(context_path, database):
    """Contract: launcher --phase prepare|launch --context exact-context.json.

    prepare must not start training. launch must enforce the context deadline,
    per-host device locks, token inheritance and TPU-side storage locality.
    Preparation uses context.json's bounded preparation deadline; only after
    fresh post-prepare proofs do we create launch-context.json with a new short
    barrier deadline. Both durations are covered by the validation receipt.
    Only the independent COMPLETE validation receipt can enable this contract.
    """
    context = json.loads(read_exact(context_path))
    resource, run = context['resource'], context['run']
    adapter = Adapter(database, experiment_id=run['experiment_id'])
    directory = adapter.run_dir(run)
    if Path(context_path).resolve() != directory / 'context.json':
        raise Blocked('Stage context is not the immutable claim-specific path')
    plan, raw, artifacts = validated_plan(directory / 'plan.json')
    if plan['experiment_id'] != run['experiment_id']:
        raise Blocked('Stage plan belongs to another experiment')
    workers=topology(resource)['worker_count']
    if sha(raw) != context['plan_sha256'] or context['contract'] != topology(plan)['contract']:
        raise Blocked('Stage plan checksum/contract mismatch')
    if (context['launch_barrier_seconds'] != plan['deployment']['launch_barrier_seconds']
            or context['deadline'] > run['created_at'] + plan['deployment']['preparation_deadline_seconds'] + 30):
        raise Blocked('Stage deadline differs from validated bounded plan')
    for name, data in artifacts.items():
        if Path(context['artifacts'][name]).resolve() != directory / (name + '-' + sha(data)):
            raise Blocked('Stage artifact path mismatch')
        if read_exact(context['artifacts'][name], 64 * 1024 * 1024) != data:
            raise Blocked('Immutable stage artifact changed')
    if plan['reserved_resource_id'] != resource['resource_id']:
        raise Blocked('Stage plan assignment mismatch')
    if (directory / 'preparation-intent.json').exists() or (directory / 'launch-intent.json').exists():
        raise Blocked('Stage already attempted; observe exact claim before any recovery')
    adapter.guard(resource, run)
    if time.time() >= context['deadline']:
        raise Blocked('Preparation deadline expired')
    before = adapter.observe(resource)
    if before['state'] != 'ABSENT' or len(before['reports']) != workers:
        raise Blocked('Fresh all-host idle preflight failed')
    launcher = context['artifacts']['controller_launcher']
    create_once(directory / 'preparation-intent.json', canonical(dict(run_id=run['run_id'],
                observed_at=time.time())), allow_existing=False)
    subprocess.run([sys.executable, launcher, '--phase', 'prepare', '--context', str(context_path)],
                   check=True, timeout=max(1, context['deadline']-time.time()))
    adapter.guard(resource, run)
    after = adapter.observe(resource)
    if (after['state'] != 'ABSENT' or len(after['reports']) != workers
            or [r['boot_id'] for r in before['reports']] != [r['boot_id'] for r in after['reports']]):
        raise Blocked('Workers changed or became occupied during preparation')
    if time.time() >= context['deadline']:
        raise Blocked('Preparation deadline expired before launch barrier')
    plan_sha=sha(canonical({k:v for k,v in plan.items() if k!='production_validation'}))
    resume=context.get('resume',{'mode':'fresh','start_step':0,'checkpoint_path':None})
    if resume.get('mode')=='recovery-pending':
        config=json.loads(artifacts['config'])
        python=f"/home/rebecca/posttraining8k-rlvr-bootstrap-{config['source_sha256']}-0/venv/bin/python"
        resume=adapter.select_recovery_checkpoint(resource,resume,config['checkpoint_dir'],plan_sha,python)
        create_once(directory/'resume-selected.json',canonical(resume),allow_existing=False)
        adapter.guard(resource,run)
        selected_after=adapter.observe(resource)
        if (selected_after['state']!='ABSENT' or len(selected_after['reports'])!=workers
                or [r['boot_id'] for r in after['reports']]!=[r['boot_id'] for r in selected_after['reports']]):
            raise Blocked('All-host idle/boot identity changed after checkpoint selection')
    elif resume.get('mode')!='fresh':raise Blocked('Stage received an invalid recovery request')
    # Never retry this dispatch within the same claim, even after transport loss.
    intent = directory / 'launch-intent.json'
    if intent.exists():
        raise Blocked('Launch already attempted; observe exact claim before any recovery')
    create_once(intent, canonical(dict(run_id=run['run_id'], observed_at=time.time())), allow_existing=False)
    launch_context = dict(context, preparation_deadline=context['deadline'],
                          deadline=int(time.time()) + context['launch_barrier_seconds'],resume=resume)
    launch_context_path = directory / 'launch-context.json'
    create_once(launch_context_path, canonical(launch_context))
    subprocess.run([sys.executable, launcher, '--phase', 'launch', '--context', str(launch_context_path)],
                   check=True, timeout=max(1, launch_context['deadline']-time.time()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True)
    parser.add_argument('--state-root', type=Path, required=True)
    args = parser.parse_args()
    stage(Path(args.stage), Database(args.state_root))
