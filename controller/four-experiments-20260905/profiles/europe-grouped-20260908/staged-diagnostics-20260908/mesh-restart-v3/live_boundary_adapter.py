"""Staged VM-local CommitAdapterOps. Importing/constructing sends no signals.

The controller must hold the fleet fence, retain the exact receipt, and persist
STOP_REQUESTED before invoking commit_boundary. This module does not mutate any
claim, launch a trainer, copy artifacts, or initialize a numerical runtime.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import time

import boundary_proof as boundary
import local_checkpoint_proof as checkpoint
from pidfd_commit import IntentBinding, PidfdCommit, digest, frozen_threads

ROOT = Path(boundary.ROOT)
SOURCE = ROOT/'source-e6988e8e108cf1923d368d7c09d2c8759f10a17fffdd5a5c69b4a85befa11cfe'
BOUNDARY_SHA = '2cdb60d527fb51d9730bd79c20b0570289f6a84dc5724395f08e483004363ea7'
VERIFIER_SHA = 'f08587bf91704453a82cac2a077dd87ef17f7791f72d0375e722331ddd521125'
MAX_PROC = 8192
MAX_FDS = 16384
MAX_PREPROOF_AGE = 24*60*60
need = boundary.require


def deadline_check(deadline):
    need(time.monotonic() < deadline, 'Local boundary inspection exhausted its deadline')


def read_local(path, limit, *, deadline, expected_sha=None):
    """Read one anchored same-filesystem regular file, including parent checks."""
    path=Path(path)
    with checkpoint.LocalTree(path.parent,local_check=False,deadline=deadline) as tree:
        with tree.child(tree.fd,path.name) as descriptor:
            before=tree.state(descriptor)
            need(stat.S_ISREG(before['mode']) and 0 <= before['size'] <= limit, 'Local artifact size/type differs')
            raw=bytearray()
            while len(raw)<before['size']:
                deadline_check(deadline)
                part=os.read(descriptor,min(1024*1024,before['size']-len(raw)))
                need(part, 'Local artifact truncated while reading')
                raw.extend(part)
            need(tree.state(descriptor)==before, 'Local artifact changed during read')
    # Reopen the actual pathname after closing the anchored read: a live FD
    # alone would not reveal an atomic replacement or renamed parent.
    with checkpoint.LocalTree(path.parent,local_check=False,deadline=deadline) as current_tree:
        with current_tree.child(current_tree.fd,path.name) as current_fd:
            need(current_tree.state(current_fd)==before,'Local artifact pathname changed during read')
    deadline_check(deadline)
    raw=bytes(raw)
    if expected_sha is not None:
        need(hashlib.sha256(raw).hexdigest()==expected_sha, 'Local artifact digest differs')
    return raw,before


def read_json(path, limit, *, deadline, expected_sha=None):
    raw,signature=read_local(path,limit,deadline=deadline,expected_sha=expected_sha)
    def unique(pairs):
        result={}
        for key,value in pairs:
            need(key not in result,'Duplicate JSON field')
            result[key]=value
        return result
    return json.loads(raw,object_pairs_hook=unique),signature


def fsync_create_once(path, payload, *, deadline):
    """Same-VM commit metadata; independent guardian handles slow fsync."""
    path=Path(path)
    with checkpoint.LocalTree(path.parent,local_check=False,deadline=deadline) as tree:
        identity=(tree.root['device'],tree.root['inode'],tree.root['mount_id'])
        fd=os.open(path.name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o600,dir_fd=tree.fd)
        with os.fdopen(fd,'wb') as stream:
            stream.write(payload);stream.flush();os.fsync(stream.fileno())
        os.fsync(tree.fd)
    with checkpoint.LocalTree(path.parent,local_check=False,deadline=deadline) as current:
        need((current.root['device'],current.root['inode'],current.root['mount_id'])==identity,'Commit directory pathname changed')
    read_local(path,len(payload),deadline=deadline,expected_sha=hashlib.sha256(payload).hexdigest())


def build_preverified_checkpoint(receipt, hf_client, *, timeout_seconds=600):
    """Expensive read-only proof BEFORE the short-lived controller intent.

    Return a JSON artifact for the caller to persist create-once on this VM.
    No archive is written; exact HF metadata is read after local hashing.
    The caller must enforce an external timeout around this pre-pause operation.
    """
    boundary.validate_receipt(receipt)
    read_local(checkpoint.__file__,1024*1024,deadline=time.monotonic()+5,expected_sha=VERIFIER_SHA)
    latest,_=read_json(ROOT/'shared/latest-durable-checkpoint.json',65536,deadline=time.monotonic()+5)
    need(latest==receipt,'Latest durable receipt changed before verification')
    local=checkpoint.verify_local_tree(ROOT/f'shared/fleet-production-{boundary.TOKEN}'/str(receipt['step']),
        receipt,timeout_seconds=timeout_seconds)
    remote=checkpoint.verify_private_payload(hf_client,receipt)
    latest,_=read_json(ROOT/'shared/latest-durable-checkpoint.json',65536,deadline=time.monotonic()+5)
    need(latest==receipt,'Latest durable receipt changed during verification')
    value=dict(schema=1,receipt=receipt,receipt_sha256=digest(receipt),verifier_sha256=VERIFIER_SHA,
        verified_at=time.time(),local=local,hf=remote)
    need(len(json.dumps(value).encode())<=checkpoint.MAX_JSON,'Preverified evidence exceeds bound')
    return value


def process_record(proc_root, pid, *, deadline):
    """Bounded /proc identity read; environment is used only for exact checks."""
    deadline_check(deadline)
    root=Path(proc_root)/str(pid)
    def read(name,limit):
        with (root/name).open('rb') as stream:raw=stream.read(limit+1)
        deadline_check(deadline)
        need(len(raw)<=limit,'Oversized process metadata')
        return raw
    raw=read('stat',4096);fields=raw[raw.rfind(b')')+2:].split()
    need(len(fields)>19,'Incomplete process stat')
    return dict(pid=pid,state=fields[0].decode(),start_ticks=int(fields[19]),
        uid=root.stat().st_uid,cmdline=read('cmdline',65536).split(b'\0'),
        environ=read('environ',262144).split(b'\0'))


def check_process_transition(before, after, *, expected_start_ticks, frozen, all_threads_stopped):
    """Distinguish scheduler transitions from exit/reuse or lost frozen proof."""
    need(before['start_ticks']==after['start_ticks']==expected_start_ticks,
         'Trainer PID identity changed during local snapshot')
    if frozen:
        need(before['state']==after['state']=='T' and all_threads_stopped is True,
             'Trainer lost its complete frozen state during local snapshot')
    else:
        ordinary={'R','S','D','I'}
        need(before['state'] in ordinary and after['state'] in ordinary,
             'Unexpected stopped, traced or exited trainer during running snapshot')


def inspect_log_binding(proc_root, owner, *, deadline):
    """Both process output descriptors must name the exact complete local log."""
    log=owner['log'];path=Path(log['path'])
    raw,info=read_local(path,boundary.MAX_LOG_BYTES,deadline=deadline)
    need((info['device'],info['inode'])==(log['device'],log['inode']),'Current log inode differs from launch epoch')
    need(hashlib.sha256(raw[:256]).hexdigest()==log['prefix_sha256'],'Current log prefix changed')
    for descriptor in (1,2):
        deadline_check(deadline)
        actual=os.stat(Path(proc_root)/str(owner['pid'])/'fd'/str(descriptor))
        need(stat.S_ISREG(actual.st_mode) and (actual.st_dev,actual.st_ino)==(info['device'],info['inode']),
            'Trainer stdout/stderr is not bound to its claimed log')
    current=path.stat(follow_symlinks=False)
    need((current.st_dev,current.st_ino,current.st_size,current.st_mtime_ns)==
         (info['device'],info['inode'],info['size'],info['mtime_ns']),'Log changed during descriptor validation')
    return raw,info


def preflight_owner(request, *, timeout_seconds=5):
    """Read-only owner/log identity for PREPARED; no stop or claim authority."""
    request.validate()
    need(type(timeout_seconds) in (int,float) and 0<timeout_seconds<=30,'Invalid preflight deadline')
    deadline=time.monotonic()+timeout_seconds
    need(Path('/proc/sys/kernel/random/boot_id').read_text().strip()==request.boot_id,'VM boot changed')
    read_local(SOURCE/'qwen3vl/grpo/runner.py',1024*1024,deadline=deadline,expected_sha=boundary.RUNNER_SHA)
    record=process_record('/proc',request.pid,deadline=deadline)
    entry=str(ROOT/f'fleet-{request.token}/multihost_entry.py')
    need(record['start_ticks']==request.start_ticks and record['state'] not in {'Z','X'}
         and entry.encode() in record['cmdline'],'Exact preflight trainer differs')
    need(b'PYTHONUNBUFFERED=1' in record['environ'] and
         ('GEO3K_DEPLOYMENT_TOKEN='+request.token).encode() in record['environ'],
         'Preflight logger or claim environment differs')
    path=ROOT/f'fleet-production-{request.token}.log'
    raw,info=read_local(path,boundary.MAX_LOG_BYTES,deadline=deadline)
    need(raw and raw.endswith(b'\n'),'Current log is incomplete')
    raw.decode('utf-8',errors='strict')
    owner=dict(pid=request.pid,start_ticks=request.start_ticks,boot_id=request.boot_id,entrypoint=entry,
        log=dict(path=str(path),device=info['device'],inode=info['inode'],
                 prefix_sha256=hashlib.sha256(raw[:256]).hexdigest()))
    checked,_=inspect_log_binding('/proc',owner,deadline=deadline)
    need(checked==raw,'Current log changed during owner preflight')
    after=process_record('/proc',request.pid,deadline=deadline)
    need(after['start_ticks']==request.start_ticks and after['state'] not in {'Z','X'},'Trainer exited during owner preflight')
    deadline_check(deadline)
    return owner


class VmCommitAdapter:
    """One exact checkpointed-stop attempt; no recovery or launch operations.

    The immutable VM intent copy is an attestation made by the controller under
    its fleet lock. It cannot independently prove remote DB ownership. The outer
    controller must retain that lock, and its durable intent fence must survive
    disconnects. verify_intent performs no network/DB operation during the pause.
    """
    def __init__(self,intent_path,expected_intent_sha256,preverified_path,*,code_manifest_path,code_manifest_sha256,hf_client):
        self.intent_path=Path(intent_path)
        self.intent_sha256=expected_intent_sha256
        self.preverified_path=Path(preverified_path)
        self.code_manifest_path=Path(code_manifest_path)
        self.code_manifest_sha256=code_manifest_sha256
        self.hf_client=hf_client
        self.guard=None;self.evidence=None;self.local_proof=None;self.code_stats=None
        self.intent=None;self.binding=None;self.request=None
        self.ownership_fence=expected_intent_sha256

    def _deadline(self):
        if self.guard is not None and self.guard.started and not self.guard.closed:
            return self.guard.deadline-self.guard.minimum_commit_remaining
        return time.monotonic()+5

    def verify_intent(self,request,binding):
        request.validate();binding.validate()
        deadline=self._deadline()
        value,_=read_json(self.intent_path,65536,deadline=deadline,expected_sha=binding.intent_sha256)
        need(binding.intent_sha256==self.intent_sha256 and digest(value)==self.intent_sha256,
             'Controller intent bytes/canonical identity differ')
        need(set(value)=={'schema','request_id','claim_token','experiment_id','shard_id','resource_id',
            'resource_identity','created_at','expires_at','phase','old_owner','replacement','receipt',
            'evidence_sha256','plan_sha256','launch_deadline','new_owner'},'Controller intent schema differs')
        need(type(value.get('schema')) is int and value['schema']==1 and value.get('phase')=='STOP_REQUESTED','Controller must already hold STOP_REQUESTED')
        need((value.get('request_id'),value.get('claim_token'),value.get('experiment_id'),value.get('shard_id'),value.get('resource_id'))==
            (binding.request_id,request.token,'qwen3vl-2b-grpo-20260904','geo3k-15epochs-seed0',request.resource),
            'Controller logical claim differs')
        identity=value.get('resource_identity',{})
        need(set(identity)=={'tpu_name','generation','queue_name','config_hash','project','zone','accelerator'}
            and (identity['tpu_name'],identity['zone'],identity['accelerator'],identity['project'])==
                (request.tpu_name,request.zone,request.accelerator,'vision-mix')
            and type(identity['generation']) is int and identity['generation']>=0
            and all(isinstance(identity[key],str) and identity[key] for key in ('queue_name','config_hash')),
            'Controller resource generation/configuration differs')
        old=value.get('old_owner',{})
        need((old.get('pid'),old.get('start_ticks'),old.get('boot_id'),old.get('entrypoint'))==
             (request.pid,request.start_ticks,request.boot_id,str(ROOT/f'fleet-{request.token}/multihost_entry.py')),
             'Controller exact old owner differs')
        target=ROOT/f'fleet-{request.token}/restart-{binding.request_id}'
        need(self.intent_path==target/f'intent-STOP_REQUESTED-{self.intent_sha256}.json' and self.code_manifest_path==target/'boundary-code-manifest.json',
             'Boundary artifacts must be in the exact immutable restart entry')
        need(value.get('replacement')==dict(entrypoint=str(target/'multihost_entry.py'),
            log_path=str(ROOT/f'fleet-production-{request.token}.log'),log_epoch=binding.request_id),
            'Replacement entry/log epoch differs')
        need(old.get('log',{}).get('path')==str(ROOT/f'fleet-production-{request.token}.log'),'Original log path differs')
        created,expires=value.get('created_at'),value.get('expires_at')
        need(type(created) in (int,float) and type(expires) in (int,float) and math.isfinite(created+expires)
             and 0<expires-created<=900 and created<=time.time()<expires
             and expires==binding.expires_unix_seconds,'Controller action lease expired or changed')
        need(value.get('launch_deadline') is None and value.get('new_owner') is None,'Stop intent already contains launch authority')
        receipt=value.get('receipt');boundary.validate_receipt(receipt)
        need(binding.checkpoint_step==receipt['step'] and binding.checkpoint_receipt_sha256==digest(receipt),'Checkpoint binding differs')
        need(re.fullmatch('[0-9a-f]{64}',str(value.get('evidence_sha256',''))) is not None,'No preverified evidence identity')
        expected_proof=ROOT/f"shared/local-checkpoint-proof-{receipt['step']:06d}-{receipt['sha256']}.json"
        need(self.preverified_path==expected_proof,'Preverified checkpoint artifact path differs')
        if self.intent is not None:need(value==self.intent,'Controller intent changed during boundary proof')
        self.intent=value;self.request=request;self.binding=binding
        return value

    def _check_code(self,deadline):
        read_local(boundary.__file__,1024*1024,deadline=deadline,expected_sha=BOUNDARY_SHA)
        read_local(checkpoint.__file__,1024*1024,deadline=deadline,expected_sha=VERIFIER_SHA)
        manifest,_=read_json(self.code_manifest_path,65536,deadline=deadline,expected_sha=self.code_manifest_sha256)
        need(isinstance(manifest,dict) and set(manifest)=={'schema','request_id','intent_sha256','files'}
            and manifest['schema']==1 and manifest['request_id']==self.binding.request_id
            and manifest['intent_sha256']==self.intent_sha256,'Code manifest scope differs')
        files=manifest['files'];old=ROOT/f'fleet-{self.request.token}'
        required={str(SOURCE/'qwen3vl/grpo/runner.py'),str(SOURCE/'qwen3vl/grpo/tracking.py'),
            str(old/'multihost_entry.py'),str(old/'resume_v6e8.sh'),str(old/'kv_tuning.py'),str(old/'grouped_tuning.py')}
        need(isinstance(files,dict) and required<=set(files) and len(files)<=64,'Incomplete reviewed source/hook manifest')
        need(files[str(SOURCE/'qwen3vl/grpo/runner.py')]==boundary.RUNNER_SHA,'Runner ordering hash differs')
        observed={}
        for filename,expected in files.items():
            path=Path(filename)
            need(path.is_absolute() and path.is_relative_to(ROOT) and '..' not in path.parts
                and re.fullmatch('[0-9a-f]{64}',str(expected)) is not None,'Unsafe source manifest path/digest')
            _,signature=read_local(path,4*1024**2,deadline=deadline,expected_sha=expected)
            observed[filename]=signature
        if self.code_stats is not None:need(observed==self.code_stats,'Reviewed code changed during boundary proof')
        self.code_stats=observed
        return boundary.RUNNER_SHA

    def _checkpoint_state(self,deadline):
        path=Path(self.local_proof['local_path'])
        with checkpoint.LocalTree(path,local_check=False,deadline=deadline) as tree:
            rows=tree.manifest()
            need(checkpoint.manifest_sha(rows)==self.local_proof['local_manifest_sha256']
                and rows==self.local_proof['manifest'],'Checkpoint stat/mount identity changed since full hashing')
            metadata,families=checkpoint._validate_metadata(tree,self.intent['receipt'],checkpoint._index(rows))
        need(metadata==self.local_proof['local_metadata'] and families==self.local_proof['state_families'],
            'Checkpoint metadata or state families changed')
        return metadata,checkpoint.manifest_sha(rows)

    def prepare_checkpoint(self,request):
        need(self.intent is not None and self.binding is not None,'Verify the controller intent first')
        self.verify_intent(request,self.binding)
        deadline=time.monotonic()+30
        artifact,_=read_json(self.preverified_path,checkpoint.MAX_JSON,deadline=deadline,expected_sha=self.intent['evidence_sha256'])
        need(set(artifact)=={'schema','receipt','receipt_sha256','verifier_sha256','verified_at','local','hf'}
            and artifact['schema']==1 and artifact['receipt']==self.intent['receipt']
            and artifact['receipt_sha256']==digest(self.intent['receipt']) and artifact['verifier_sha256']==VERIFIER_SHA,
            'Preverified evidence schema/receipt/verifier differs')
        need(type(artifact['verified_at']) in (int,float),'Invalid preverified timestamp')
        age=time.time()-artifact['verified_at']
        need(math.isfinite(age) and 0<=age<=MAX_PREPROOF_AGE,'Preverified checkpoint evidence is stale or from the future')
        self.local_proof=artifact['local']
        receipt=self.intent['receipt']
        need(isinstance(self.local_proof,dict) and set(self.local_proof)=={'local_path','filesystem','local_metadata',
            'state_families','local_archive_sha256','local_archive_bytes','local_manifest_sha256','manifest'},
            'Unsupported local full-state proof schema')
        need(self.local_proof['local_path']==str(ROOT/f'shared/fleet-production-{request.token}'/str(receipt['step']))
            and self.local_proof['local_archive_sha256']==receipt['sha256'] and self.local_proof['local_archive_bytes']==receipt['bytes']
            and self.local_proof['filesystem'] in checkpoint.LOCAL_FILESYSTEMS
            and self.local_proof['local_manifest_sha256']==checkpoint.manifest_sha(self.local_proof['manifest']),
            'Local full-state proof path/archive/manifest differs')
        self._check_code(deadline)
        metadata,manifest_sha=self._checkpoint_state(deadline)
        latest,_=read_json(ROOT/'shared/latest-durable-checkpoint.json',65536,deadline=deadline)
        need(latest==self.intent['receipt'],'Latest receipt differs from the controller-retained checkpoint')
        need(self.guard is None,'Fresh HF metadata must precede guardian construction')
        fresh_hf=checkpoint.verify_private_payload(self.hf_client,receipt)
        need(fresh_hf==artifact['hf'],'Private HF metadata changed since full-state preproof')
        self.verify_intent(request,self.binding)
        metadata,manifest_sha=self._checkpoint_state(time.monotonic()+30)
        fields={key:self.local_proof[key] for key in ('local_path','local_archive_sha256','local_archive_bytes')}
        evidence=boundary.CheckpointEvidence(receipt=self.intent['receipt'],retained_receipt=self.intent['receipt'],
            local_metadata=metadata,local_manifest_sha256=manifest_sha,
            state_families=frozenset(self.local_proof['state_families']),**fields,**artifact['hf'])
        evidence.validate(request)
        self.evidence=evidence
        return evidence

    def _host_state(self,deadline):
        request=self.request;owner=self.intent['old_owner']
        frozen=self.guard is not None and self.guard.started and not self.guard.closed
        boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        need(boot==request.boot_id,'VM boot changed')
        target=process_record('/proc',request.pid,deadline=deadline)
        need(target['start_ticks']==request.start_ticks,'Exact trainer PID was reused')
        need(target['state']=='T' if frozen else target['state'] in {'R','S','D','I'},
             'Trainer state does not match running or frozen observation phase')
        need(owner['entrypoint'].encode() in target['cmdline'],'Trainer entrypoint changed')
        expected_env={'GEO3K_DEPLOYMENT_TOKEN':request.token,'PYTHONUNBUFFERED':'1',
            'GEO3K_RECOVERY_STEP':'20','GEO3K_RECOVERY_ROLLOUT_STEP':'5','GEO3K_TOPOLOGY':'v6e-8',
            'GEO3K_CHECKPOINT_TRANSPORT':'huggingface','GEO3K_EXPECTED_ZONE':'europe-west4-a','JAX_PROCESS_ID':'0'}
        need(all((key+'='+value).encode() in target['environ'] for key,value in expected_env.items()),'Trainer environment/logger/restore contract differs')
        trainers=[];seen=0
        with os.scandir('/proc') as processes:
            for item in processes:
                deadline_check(deadline)
                if not item.name.isdecimal():continue
                seen+=1;need(seen<=MAX_PROC,'Process enumeration exceeds bound')
                try:
                    if item.stat(follow_symlinks=False).st_uid!=target['uid']:continue
                    record=process_record('/proc',int(item.name),deadline=deadline)
                except FileNotFoundError:continue
                if record['state'] in {'Z','X'}:continue
                if any(value.endswith(b'/multihost_entry.py') for value in record['cmdline']):
                    trainers.append((record['pid'],record['start_ticks']))
        need(trainers==[(request.pid,request.start_ticks)],'Another trainer or unknown process ownership exists')
        with os.scandir('/dev/vfio') as entries:
            devices=sorted(str(Path('/dev/vfio')/entry.name) for entry in entries if entry.name.isdecimal())
        need(len(devices)==8,'VFIO chip topology changed')
        device_ids={}
        for name in devices:
            info=os.stat(name,follow_symlinks=False)
            need(stat.S_ISCHR(info.st_mode),'VFIO device is not the expected character device')
            device_ids[info.st_rdev]=name
        need(len(device_ids)==8,'Duplicate VFIO device identity')
        owned=set();seen=0
        with os.scandir(f'/proc/{request.pid}/fd') as entries:
            for entry in entries:
                deadline_check(deadline);seen+=1;need(seen<=MAX_FDS,'Trainer descriptor count exceeds bound')
                try:info=os.stat(entry.path)
                except FileNotFoundError:continue
                if stat.S_ISCHR(info.st_mode) and info.st_rdev in device_ids:owned.add(info.st_rdev)
        need(owned==set(device_ids),'Trainer does not hold all eight exact VFIO devices')
        remaining=deadline-time.monotonic()
        need(remaining>0.1,'Insufficient time for device owner verification')
        result=subprocess.run(['sudo','-n','fuser',*devices],capture_output=True,text=True,timeout=min(0.75,remaining))
        values=result.stdout.split()
        need(result.returncode==0 and values and all(value.isdecimal() for value in values)
            and not any(word in result.stderr.lower() for word in ('permission denied','cannot','error','warning')),
            'Global VFIO ownership probe failed or is ambiguous')
        foreign=tuple(sorted({int(value) for value in values}-{request.pid}))
        need(not foreign and {int(value) for value in values}=={request.pid},'A foreign device owner exists')
        log,log_info=inspect_log_binding('/proc',owner,deadline=deadline)
        stopped=frozen and frozen_threads(request,deadline=deadline)
        after=process_record('/proc',request.pid,deadline=deadline)
        check_process_transition(target,after,expected_start_ticks=request.start_ticks,
            frozen=frozen,all_threads_stopped=stopped)
        return dict(boot=boot,state=after['state'],all_threads_stopped=stopped,trainer_count=len(trainers),
            foreign_device_pids=foreign,log_bytes=log,log_complete=bool(log) and log.endswith(b'\n'),
            log_identity=(log_info['device'],log_info['inode']))

    def snapshot(self,request,evidence):
        need(evidence is self.evidence,'Snapshot must use this adapter\'s verified checkpoint evidence')
        self.verify_intent(request,self.binding)
        deadline=self._deadline()
        runner_sha=self._check_code(deadline)
        metadata,manifest_sha=self._checkpoint_state(deadline)
        latest,_=read_json(ROOT/'shared/latest-durable-checkpoint.json',65536,deadline=deadline)
        host=self._host_state(deadline)
        deadline_check(deadline)
        return boundary.Snapshot(token=request.token,resource=request.resource,boot_id=host['boot'],pid=request.pid,
            start_ticks=request.start_ticks,ownership_fence=self.ownership_fence,claim_current=True,workers=1,chips=8,
            trainer_count=host['trainer_count'],foreign_device_pids=host['foreign_device_pids'],process_state=host['state'],
            all_threads_stopped=host['all_threads_stopped'],runner_sha256=runner_sha,log_bytes=host['log_bytes'],
            log_complete=host['log_complete'],log_bound_to_process=True,log_identity=host['log_identity'],
            checkpoint_metadata=metadata,checkpoint_manifest_sha256=manifest_sha,latest_durable_receipt=latest)

    def make_commit_guard(self,request,binding,seconds):
        need(self.guard is None and self.evidence is not None,'Guard requires one completed pre-pause proof')
        self.verify_intent(request,binding)
        outcome=self.intent_path.parent/f'guardian-outcome-{binding.request_id}.json'
        self.guard=PidfdCommit(request,binding,outcome,seconds=seconds)
        return self.guard

    def persist_stop_requested(self,request,binding,proof):
        need(self.guard is not None,'No independently armed guardian')
        self.guard.assert_active();self.verify_intent(request,binding)
        actual=dict(proof);proof_sha=actual.pop('proof_sha256',None)
        need(digest(actual)==proof_sha and actual['request_id']==binding.request_id
            and actual['intent_sha256']==binding.intent_sha256 and actual['guard_nonce']==self.guard.nonce,
            'Frozen proof and commit attempt disagree')
        payload=json.dumps(dict(schema=1,kind='geo3k_checkpointed_stop_attempt',proof=proof),
            sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        path=self.intent_path.parent/f'stop-request-{self.guard.nonce}.json'
        fsync_create_once(path,payload,deadline=self._deadline())
        self.guard.assert_active()
        return dict(request_id=binding.request_id,intent_sha256=binding.intent_sha256,
            proof_sha256=proof_sha,guard_nonce=self.guard.nonce,
            commit_record_sha256=hashlib.sha256(payload).hexdigest())
