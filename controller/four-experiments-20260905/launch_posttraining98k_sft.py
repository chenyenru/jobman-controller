#!/usr/bin/env python3
"""Direct-HF, no-GCS controller transport for PostTraining9.8k SFT."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import stat
import subprocess
import tempfile
import time


CONTRACT = "posttraining98k-sft-direct-hf-v1"
REPO_ROOT = Path("/home/rebecca/repo/AfterPretraining")
CAPSULE_BUILDER = REPO_ROOT / "data/sft_posttraining98k/build_source_capsule.py"
REMOTE_BASE = "/home/rebecca/jobman-posttraining98k-sft-deployments"
# Prefer the TPU VM's root disk for source, caches, logs, and transient
# checkpoints.  The controller requires a fresh free-space observation before
# every launch; durable recovery still comes only from exact direct-HF
# checkpoint receipts, never from this ephemeral Spot disk.
RUNTIME_BASE = "/home/rebecca/posttraining98k-sft"
MIN_RUNTIME_FREE_BYTES = 32 * 1024**3
HF_TOKEN_FILE = "/home/rebecca/.cache/huggingface/token"
WANDB_NETRC_FILE = "/home/rebecca/.netrc"
WANDB = {
    "enabled": True,
    "entity": "yec01764",
    "project": "afterpretraining-sft",
    "mode": "online",
}
DATASET = {
    "repo_id": "dureduck/PostTraining9.8k",
    "revision": "e714a7fec65d4548650cffe42fc5177fd266684f",
    "parquet_sha256": "944e5d13bd07051965a23a40413f8f6ba1b13a80341ed1ce5505e5389806b469",
}
SPECS = {
    "olmo3-7b-base-posttraining98k": {
        "accelerator": "v6e-32", "workers": 8,
        "model": ("allenai/Olmo-3-1025-7B", "a81bae42db3975be1671e27b9c9a56da1a9f980f"),
        "final_repo": "dureduck/Olmo-3-1025-7B-PostTraining9.8K-SFT",
    },
    "gemma3-1b-pt-posttraining98k": {
        "accelerator": "v6e-8", "workers": 1,
        "model": ("google/gemma-3-1b-pt", "fcf18a2a879aab110ca39f8bffbccd5d49d8eb29"),
        "final_repo": "dureduck/gemma-3-1b-pt-PostTraining9.8K-SFT",
    },
    "gemma3-1b-it-posttraining98k-smallbatch": {
        "accelerator": "v6e-8", "workers": 1,
        "model": ("google/gemma-3-1b-it", "dcc83ea841ab6100d6b47a070329e1ba4cf78752"),
        "final_repo": "dureduck/gemma-3-1b-it-PostTraining9.8K-SFT-SmallBatch",
    },
}
SPECS["olmo3-7b-base-posttraining98k-think-recipe"] = dict(SPECS["olmo3-7b-base-posttraining98k"], accelerator="v6e-32", workers=8)
SPECS['gemma3-1b-pt-posttraining98k-batch16'] = dict(SPECS["gemma3-1b-pt-posttraining98k"], final_repo='dureduck/gemma-3-1b-pt-PostTraining9.8K-SFT-Batch16')

HF_REPO_RE = re.compile(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*")
HEX40_RE = re.compile(r"[0-9a-f]{40}")
HEX64_RE = re.compile(r"[0-9a-f]{64}")
PUBLICATION_STAGES = frozenset({
    "INITIALIZATION_STARTED",
    "REPOSITORY_VALIDATION_STARTED",
    "REPOSITORY_VALIDATION_COMPLETED",
    "RECOVERY_VALIDATION_STARTED",
    "RECOVERY_VALIDATION_COMPLETED",
    "MODEL_GATHER_STARTED",
    "MODEL_GATHER_COMPLETED",
    "MODEL_SERIALIZATION_UPLOAD_STARTED",
    "MODEL_SERIALIZATION_UPLOAD_COMPLETED",
    "METADATA_UPLOAD_STARTED",
    "METADATA_UPLOAD_COMPLETED",
    "PUBLICATION_VERIFICATION_STARTED",
    "PUBLICATION_VERIFICATION_COMPLETED",
})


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


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def canonical_sha256(value: object) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint_repo_id(base_repo: str, run_id: str, step: int) -> str:
    owner, base_name = base_repo.split("/", 1)
    run_fragment = re.sub(r"[^A-Za-z0-9._-]+", "-", run_id).strip("-.")[:24]
    run_digest = hashlib.sha256(run_id.encode()).hexdigest()[:10]
    suffix = f"-ckpt-{run_fragment}-{run_digest}-s{step:08d}"
    return f"{owner}/{base_name[:96 - len(suffix)].rstrip('-.')}{suffix}"


def recovery_pointer_repo_id(base_repo: str, run_id: str) -> str:
    owner, base_name = base_repo.split("/", 1)
    run_fragment = re.sub(r"[^A-Za-z0-9._-]+", "-", run_id).strip("-.")[:24]
    run_digest = hashlib.sha256(run_id.encode()).hexdigest()[:10]
    suffix = f"-ptr-{run_fragment}-{run_digest}"
    return f"{owner}/{base_name[:96 - len(suffix)].rstrip('-.')}{suffix}"


def validate_controller_token(path: Path = Path(HF_TOKEN_FILE)) -> Path:
    """Require one controller-owned, non-link, private token without reading it."""
    absolute = Path(os.path.abspath(path))
    try:
        metadata = absolute.lstat()
    except OSError as exc:
        raise RuntimeError("controller Hugging Face token is unavailable") from exc
    if (absolute.is_symlink() or not stat.S_ISREG(metadata.st_mode)
            or metadata.st_uid != os.getuid() or stat.S_IMODE(metadata.st_mode) != 0o600
            or metadata.st_size < 1 or metadata.st_size > 64 * 1024):
        raise RuntimeError("controller Hugging Face token fails exact owner/mode/file checks")
    return absolute


def validate_controller_wandb(path: Path = Path(WANDB_NETRC_FILE)) -> Path:
    """Require one private api.wandb.ai netrc without exposing its secret."""
    absolute = Path(os.path.abspath(path))
    try:
        metadata = absolute.lstat()
        fields = absolute.read_text().split()
    except OSError as exc:
        raise RuntimeError("controller W&B authorization is unavailable") from exc
    if (absolute.is_symlink() or not stat.S_ISREG(metadata.st_mode)
            or metadata.st_uid != os.getuid() or stat.S_IMODE(metadata.st_mode) != 0o600
            or metadata.st_size < 1 or metadata.st_size > 4096
            or len(fields) != 6 or fields[0] != "machine" or fields[1] != "api.wandb.ai"
            or fields[2] != "login" or not fields[3]
            or fields[4] != "password" or len(fields[5]) < 32):
        raise RuntimeError("controller W&B authorization fails exact owner/mode/host checks")
    return absolute


def validate_context(raw: str, phase: str) -> dict:
    if len(raw.encode()) > 256 * 1024:
        raise RuntimeError("SFT launch context is too large")
    value = json.loads(raw)
    resource = value.get("resource", {})
    profile = value.get("profile")
    spec = SPECS.get(profile)
    this_file = Path(__file__).resolve()
    if (value.get("version") != 1 or value.get("contract") != CONTRACT or spec is None
            or value.get("launcher_sha256") != sha256(this_file)
            or value.get("dataset") != DATASET or value.get("transport") != "direct-hugging-face"
            or value.get("gcs_access") is not False or value.get("normalization") != "none"
            or value.get("expected_workers") != spec["workers"]
            or value.get("model") != {"repo_id": spec["model"][0], "revision": spec["model"][1]}
            or value.get("final_repo") not in spec.get(
                "allowed_final_repos", (spec["final_repo"],)
            )
            or value.get("wandb") != WANDB
            or value.get("recovery_repo") != value.get("final_repo") + "-full-state-recovery"):
        raise RuntimeError("invalid immutable SFT launch contract")
    if (resource.get("project") != "vision-mix" or logical_accelerator(resource) != spec["accelerator"]
            or not re.fullmatch(r"[a-z][a-z0-9-]{2,62}", str(resource.get("tpu_name", "")))
            or not re.fullmatch(r"[a-z]+-[a-z]+\d+-[a-z]", str(resource.get("zone", "")))):
        raise RuntimeError("invalid exact TPU identity")
    run = value.get("run")
    if run is not None:
        if (run.get("resource_id") != resource.get("resource_id")
                or run.get("tpu_name") != resource.get("tpu_name")
                or run.get("zone") != resource.get("zone")
                or not re.fullmatch(r"[0-9a-f]{32}", str(run.get("run_id", "")))
                or not re.fullmatch(r"[0-9a-f]{32}", str(run.get("claim_token", "")))):
            raise RuntimeError("invalid exact external-run claim")
    lost_runs = value.get("lost_runs", [])
    lost_run_ids = value.get("lost_run_ids", [])
    if (not isinstance(lost_runs, list) or not isinstance(lost_run_ids, list)
            or lost_run_ids != [item.get("run_id") for item in lost_runs]
            or len(set(lost_run_ids)) != len(lost_runs)
            or any(not re.fullmatch(r"[0-9a-f]{32}", str(item.get("run_id", "")))
                   or not re.fullmatch(r"[0-9a-f]{32}", str(item.get("claim_token", "")))
                   or item.get("experiment_id") != value.get("experiment_id")
                   or not re.fullmatch(r"[a-z][a-z0-9-]+:[0-9]+", str(item.get("resource_id", "")))
                   or not re.fullmatch(r"[a-z][a-z0-9-]{2,62}", str(item.get("tpu_name", "")))
                   or not re.fullmatch(r"[a-z]+-[a-z]+\d+-[a-z]", str(item.get("zone", "")))
                   for item in lost_runs)):
        raise RuntimeError("invalid exact LOST-run identities")
    for lost in lost_runs:
        receipt = lost.get("failed_before_production")
        runtime_failure = lost.get("runtime_failure")
        if (runtime_failure is not None
                and (not isinstance(runtime_failure, str)
                     or not 0 < len(runtime_failure) <= 1500)):
            raise RuntimeError("invalid persisted runtime failure")
        if receipt is None:
            continue
        payload = dict(receipt) if isinstance(receipt, dict) else {}
        claimed = payload.pop("manifest_sha256", None)
        if (claimed != canonical_sha256(payload) or receipt.get("producer_run_id") != lost["run_id"]
                or receipt.get("claim_token") != lost["claim_token"]
                or receipt.get("phase") not in {"STAGING", "PREFLIGHT"}
                or receipt.get("preflight_marker_present") is not False):
            raise RuntimeError("invalid persisted failed-before-production receipt")
    if phase == "launch":
        if run is None or not time.time() < value.get("deadline", 0) <= time.time() + 660:
            raise RuntimeError("missing, expired, or excessive launch deadline")
        resume = value.get("resume", {})
        if isinstance(resume, dict) and resume.get("mode") == "huggingface":
            producer = {item["run_id"]: item for item in lost_runs}.get(
                resume.get("producer_run_id")
            )
            pointer_repo = resume.get("pointer_repo_id")
            pointer_path = resume.get("pointer_path")
            allowed_pointers = {
                (
                    recovery_pointer_repo_id(
                        value["recovery_repo"], str(resume.get("producer_run_id") or "")
                    ),
                    "latest-recovery.json",
                ),
                (
                    value["recovery_repo"],
                    f"runs/{resume.get('producer_run_id')}/latest-recovery.json",
                ),
            }
            if (producer is None
                    or resume.get("producer_claim_token") != producer["claim_token"]
                    or resume.get("transport") != "direct-hugging-face"
                    or resume.get("gcs_access") is not False
                    or resume.get("profile") != profile
                    or not HF_REPO_RE.fullmatch(str(resume.get("repo_id", "")))
                    or not HEX40_RE.fullmatch(str(resume.get("revision", "")))
                    or type(resume.get("optimizer_step")) is not int
                    or resume["optimizer_step"] <= 0
                    or resume.get("process_count") != spec["workers"]
                    or not HEX64_RE.fullmatch(str(resume.get("source_manifest_sha256", "")))
                    or not re.fullmatch(r"[A-Za-z0-9._/-]+", str(resume.get("checkpoint_path_prefix", "")))
                    or str(resume.get("checkpoint_path_prefix", "")).startswith("/")
                    or ".." in str(resume.get("checkpoint_path_prefix", "")).split("/")
                    or resume.get("checkpoint_manifest_path") is None
                    or not re.fullmatch(r"[A-Za-z0-9._/-]+", str(resume.get("checkpoint_manifest_path", "")))
                    or str(resume.get("checkpoint_manifest_path", "")).startswith("/")
                    or ".." in str(resume.get("checkpoint_manifest_path", "")).split("/")
                    or not HEX64_RE.fullmatch(str(resume.get("checkpoint_manifest_sha256", "")))
                    or (pointer_repo, pointer_path) not in allowed_pointers
                    or not HEX40_RE.fullmatch(str(resume.get("pointer_revision", "")))
                    or not HEX64_RE.fullmatch(str(resume.get("pointer_manifest_sha256", "")))):
                raise RuntimeError("invalid exact direct-Hugging-Face recovery receipt")
            legacy_prefix = (
                f"runs/{producer['run_id']}/checkpoints/run-{resume['optimizer_step']}/workers"
            )
            legacy_manifest = (
                f"runs/{producer['run_id']}/checkpoints/run-{resume['optimizer_step']}/manifest.json"
            )
            if resume["repo_id"] == value["recovery_repo"]:
                if (resume["checkpoint_path_prefix"] != legacy_prefix
                        or resume["checkpoint_manifest_path"] != legacy_manifest
                        or resume["revision"] != resume["pointer_revision"]):
                    raise RuntimeError("invalid exact legacy Hugging Face recovery layout")
            elif (resume["checkpoint_path_prefix"] != "workers"
                    or resume["checkpoint_manifest_path"] != "manifest.json"
                    or resume["repo_id"] != checkpoint_repo_id(
                        value["recovery_repo"], producer["run_id"], resume["optimizer_step"]
                    )):
                raise RuntimeError("invalid exact per-checkpoint Hugging Face recovery layout")
        elif resume != {"mode": "fresh", "optimizer_step": 0}:
            receipt = resume.get("failed_before_production") if isinstance(resume, dict) else None
            payload = dict(receipt or {})
            claimed = payload.pop("manifest_sha256", None)
            lost = {item["run_id"]: item for item in lost_runs}
            producer = lost.get(resume.get("retry_of")) if isinstance(resume, dict) else None
            # A failed upload is not authorization to discard trained state.
            # Only a proven pre-production failure can reuse step zero here.
            if (not isinstance(receipt, dict) or claimed != canonical_sha256(payload)
                    or producer is None or receipt.get("producer_run_id") != producer["run_id"]
                    or receipt.get("claim_token") != producer["claim_token"]
                    or receipt.get("phase") not in {"STAGING", "PREFLIGHT"}
                    or receipt.get("preflight_marker_present") is not False
                    or resume.get("mode") != "fresh" or resume.get("optimizer_step") != 0):
                raise RuntimeError("this deployment accepts only an exact failed-before-production retry")
    if "gs:" in raw.lower() or "cloud_storage" in raw.lower():
        raise RuntimeError("prohibited storage transport in launch context")
    return value


def gcloud(context: dict, worker: int, verb: str, *args: str, timeout: int) -> str:
    resource = context["resource"]
    if verb == "ssh":
        args = tuple("--command=" + partition_command(resource,worker,a[len("--command="):]) if a.startswith("--command=") else a for a in args)
    command = ["gcloud", "compute", "tpus", "tpu-vm", verb]
    if verb == "scp":
        command.extend(args)
    else:
        command.append(resource["tpu_name"])
        command.extend(args)
    command.extend(["--project=vision-mix", "--zone=" + resource["zone"], "--worker=" + str(physical_worker(resource,worker))])
    result = subprocess.run(command, capture_output=True, text=True, timeout=max(timeout, 90))
    if result.returncode:
        raise RuntimeError(f"bounded TPU {verb} failed for worker {worker}: {result.stderr[-800:]}")
    return result.stdout


REMOTE_PROBE = r'''
import glob,hashlib,json,math,os,re,stat,subprocess,time,urllib.error,urllib.parse,urllib.request
from pathlib import Path

def md(path):
    request=urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/'+path,
                                   headers={'Metadata-Flavor':'Google'})
    with urllib.request.urlopen(request,timeout=5) as response:return response.read().decode()

def canonical_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def checkpoint_repo(base_repo,run_id,step):
    owner,base_name=base_repo.split('/',1)
    fragment=re.sub(r'[^A-Za-z0-9._-]+','-',run_id).strip('-.')[:24]
    digest=hashlib.sha256(run_id.encode()).hexdigest()[:10]
    suffix=f'-ckpt-{fragment}-{digest}-s{step:08d}'
    return f"{owner}/{base_name[:96-len(suffix)].rstrip('-.')}{suffix}"

def pointer_repo(base_repo,run_id):
    owner,base_name=base_repo.split('/',1)
    fragment=re.sub(r'[^A-Za-z0-9._-]+','-',run_id).strip('-.')[:24]
    digest=hashlib.sha256(run_id.encode()).hexdigest()[:10]
    suffix=f'-ptr-{fragment}-{digest}'
    return f"{owner}/{base_name[:96-len(suffix)].rstrip('-.')}{suffix}"

def hf_json(repo_id,revision,path,token,missing_ok=False):
    quoted_repo=urllib.parse.quote(repo_id,safe='/')
    quoted_revision=urllib.parse.quote(revision,safe='')
    quoted_path=urllib.parse.quote(path,safe='/')
    url=f'https://huggingface.co/{quoted_repo}/resolve/{quoted_revision}/{quoted_path}'
    request=urllib.request.Request(url,headers={'Authorization':'Bearer '+token})
    try:
      with urllib.request.urlopen(request,timeout=10) as response:
        length=response.headers.get('content-length')
        if length is not None and int(length)>65536:raise RuntimeError('HF JSON is excessive')
        body=response.read(65537)
        if len(body)>65536:raise RuntimeError('HF JSON is excessive')
        response_revision=response.headers.get('x-repo-commit','')
    except urllib.error.HTTPError as exc:
      if missing_ok and exc.code==404:return None,None
      raise RuntimeError(f'HF exact JSON request failed with HTTP {exc.code}') from exc
    if not re.fullmatch(r'[0-9a-f]{40}',response_revision):
      raise RuntimeError('HF JSON response lacks exact x-repo-commit')
    try:value=json.loads(body)
    except (UnicodeDecodeError,json.JSONDecodeError) as exc:
      raise RuntimeError('HF exact JSON is malformed') from exc
    if not isinstance(value,dict):raise RuntimeError('HF exact JSON is not an object')
    return value,response_revision

def hf_recovery_pointer(lost):
    token_path=Path('/home/rebecca/.cache/huggingface/token')
    metadata=token_path.lstat()
    if (token_path.is_symlink() or not stat.S_ISREG(metadata.st_mode)
        or metadata.st_uid!=os.getuid() or stat.S_IMODE(metadata.st_mode)!=0o600):
      raise RuntimeError('HF token fails exact owner/regular-file/mode validation')
    token=token_path.read_text().strip()
    if not token or len(token)>65536:raise RuntimeError('HF token is empty or excessive')
    base_repo=os.environ['JOBMAN_RECOVERY_REPO']
    producer=lost['run_id']
    pointer=None
    pointer_revision=None
    pointer_repo_id=None
    pointer_path=None
    # Prefer the bounded private per-run pointer repository.  Fall back to one
    # exact legacy path so old checkpoints remain recoverable without a Hub
    # repository listing.
    for candidate_repo,candidate_path in (
        (pointer_repo(base_repo,producer),'latest-recovery.json'),
        (base_repo,f'runs/{producer}/latest-recovery.json'),
    ):
      candidate,candidate_revision=hf_json(
          candidate_repo,'main',candidate_path,token,missing_ok=True)
      if candidate is not None:
        pointer=candidate
        pointer_revision=candidate_revision
        pointer_repo_id=candidate_repo
        pointer_path=candidate_path
        break
    if pointer is None:return None
    claimed=pointer.get('manifest_sha256')
    payload={key:value for key,value in pointer.items() if key!='manifest_sha256'}
    if not re.fullmatch(r'[0-9a-f]{64}',str(claimed)) or claimed!=canonical_hash(payload):
      raise RuntimeError('HF pointer canonical manifest hash mismatch')
    step=pointer.get('optimizer_step')
    process_count=pointer.get('process_count')
    source_hash=pointer.get('source_manifest_sha256')
    if (pointer.get('run_id')!=producer or pointer.get('profile')!=os.environ['JOBMAN_PROFILE']
        or type(step) is not int or step<=0
        or process_count!=int(os.environ['JOBMAN_EXPECTED_WORKERS'])
        or not re.fullmatch(r'[0-9a-f]{64}',str(source_hash))
        or pointer.get('contains_model_state') is not True
        or pointer.get('contains_optimizer_state') is not True):
      raise RuntimeError('HF pointer identity, step, topology, or state contract mismatch')
    if pointer.get('version') in (2,3):
      repo_id=pointer.get('checkpoint_repo_id')
      revision=pointer.get('checkpoint_revision')
      prefix=pointer.get('checkpoint_path_prefix')
      manifest_path=pointer.get('checkpoint_manifest_path')
      checkpoint_hash=pointer.get('checkpoint_manifest_sha256')
      if (pointer.get('transport')!='direct-hugging-face' or pointer.get('gcs_access') is not False
          or not re.fullmatch(r'[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*',str(repo_id))
          or repo_id!=checkpoint_repo(base_repo,producer,step)
          or not re.fullmatch(r'[0-9a-f]{40}',str(revision))
          or prefix!='workers' or manifest_path!='manifest.json'
          or not re.fullmatch(r'[0-9a-f]{64}',str(checkpoint_hash))
          or (pointer.get('version')==3
              and pointer.get('checkpoint_layout')!='worker-tar-v1')):
        raise RuntimeError('HF checkpoint pointer target is invalid')
    elif pointer.get('version')==1:
      if (pointer_repo_id!=base_repo
          or pointer_path!=f'runs/{producer}/latest-recovery.json'):
        raise RuntimeError('legacy HF recovery pointer is outside its exact base path')
      repo_id=base_repo
      revision=pointer_revision
      prefix=f'runs/{producer}/checkpoints/run-{step}/workers'
      manifest_path=f'runs/{producer}/checkpoints/run-{step}/manifest.json'
      checkpoint_hash=claimed
    else:
      raise RuntimeError('unsupported HF recovery pointer version')
    checkpoint_manifest,checkpoint_response_revision=hf_json(
        repo_id,revision,manifest_path,token)
    checkpoint_claimed=checkpoint_manifest.get('manifest_sha256')
    checkpoint_payload={key:value for key,value in checkpoint_manifest.items()
                        if key!='manifest_sha256'}
    if (checkpoint_response_revision!=revision or checkpoint_claimed!=checkpoint_hash
        or checkpoint_claimed!=canonical_hash(checkpoint_payload)
        or checkpoint_manifest.get('run_id')!=producer
        or checkpoint_manifest.get('profile')!=pointer['profile']
        or checkpoint_manifest.get('optimizer_step')!=step
        or checkpoint_manifest.get('process_count')!=process_count
        or checkpoint_manifest.get('source_manifest_sha256')!=source_hash
        or checkpoint_manifest.get('contains_model_state') is not True
        or checkpoint_manifest.get('contains_optimizer_state') is not True):
      raise RuntimeError('HF checkpoint manifest hash, identity, step, topology, or commit mismatch')
    if pointer.get('version') in (2,3) and (
        checkpoint_manifest.get('version')!=pointer.get('version')
        or checkpoint_manifest.get('transport')!='direct-hugging-face'
        or checkpoint_manifest.get('gcs_access') is not False
        or checkpoint_manifest.get('checkpoint_repo_id')!=repo_id
        or checkpoint_manifest.get('checkpoint_path_prefix')!='workers'
        or (pointer.get('version')==3
            and checkpoint_manifest.get('checkpoint_layout')!='worker-tar-v1')):
      raise RuntimeError('HF checkpoint manifest layout or transport mismatch')
    return {'mode':'huggingface','transport':'direct-hugging-face','gcs_access':False,
            'producer_run_id':producer,'producer_claim_token':lost['claim_token'],
            'profile':pointer['profile'],'repo_id':repo_id,'revision':revision,
            'optimizer_step':step,'process_count':process_count,
            'source_manifest_sha256':source_hash,'checkpoint_path_prefix':prefix,
            'checkpoint_manifest_path':manifest_path,
            'checkpoint_manifest_sha256':checkpoint_hash,
            'checkpoint_layout':pointer.get('checkpoint_layout'),
            'pointer_repo_id':pointer_repo_id,'pointer_revision':pointer_revision,
            'pointer_path':pointer_path,'pointer_manifest_sha256':claimed}

def latest_hf_recovery_pointer(training_lost):
    # A production attempt can be preempted before its first periodic upload.
    # In that case its exact pointer is simply absent, so continue to the most
    # recent older durable checkpoint.  Any pointer that exists but fails
    # validation remains a hard error: never bypass malformed or tampered
    # recovery state by silently falling farther back.
    for lost in reversed(training_lost):
      resume=hf_recovery_pointer(lost)
      if resume is not None:return resume
    return None

run_id=os.environ.get('JOBMAN_RUN_ID','')
claim=os.environ.get('JOBMAN_CLAIM_TOKEN','')
lost_runs=json.loads(os.environ.get('JOBMAN_LOST_RUNS_JSON','[]'))
expected_accelerator=os.environ['JOBMAN_EXPECTED_ACCELERATOR']
runtime_base=Path(os.environ['JOBMAN_RUNTIME_BASE'])
root=runtime_base/run_id if run_id else None
marker=root/'jobman-runtime.json' if root else None
runtime={}
if marker and marker.is_file():
    try:runtime=json.loads(marker.read_text())
    except Exception:runtime={}

def bounded_publication_failure(path):
  """Read one exact local failure marker without directory discovery."""
  descriptor=None
  try:
    descriptor=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    metadata=os.fstat(descriptor)
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_size<=0:return None
    raw=os.read(descriptor,4097)
  except OSError:return None
  finally:
    if descriptor is not None:os.close(descriptor)
  truncated=len(raw)>4096
  value=raw[:4096].decode('utf-8','replace')
  value=re.sub(r'(?i)(authorization\s*:\s*bearer)\s+\S+',r'\1 [REDACTED]',value)
  value=re.sub(r'\bhf_[A-Za-z0-9]{8,}\b','[REDACTED_HF_TOKEN]',value)
  value=re.sub(r'[\x00-\x08\x0b-\x1f\x7f]+','?',value)
  value=' '.join(value.split())
  suffix=' [truncated]' if truncated else ''
  return (value[:1000-len(suffix)]+suffix) if value else None

def bounded_scope_log(path):
  """Capture a small exact current-run log tail; never discover files."""
  descriptor=None
  try:
    descriptor=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    metadata=os.fstat(descriptor)
    if not stat.S_ISREG(metadata.st_mode):return None
    offset=max(0,metadata.st_size-8192)
    os.lseek(descriptor,offset,os.SEEK_SET)
    raw=os.read(descriptor,8192)
    if offset and b'\n' in raw:raw=raw.split(b'\n',1)[1]
    return raw.decode('utf-8','replace')
  except OSError:return None
  finally:
    if descriptor is not None:os.close(descriptor)

def bounded_runtime_failure(path):
  """Return bounded exception evidence from one exact current scope log."""
  descriptor=None
  try:
    descriptor=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    metadata=os.fstat(descriptor)
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_size<=0:return None
    offset=max(0,metadata.st_size-65536)
    os.lseek(descriptor,offset,os.SEEK_SET)
    raw=os.read(descriptor,65536)
  except OSError:return None
  finally:
    if descriptor is not None:os.close(descriptor)
  value=raw.decode('utf-8','replace')
  value=re.sub(r'(?i)(authorization\s*:\s*bearer)\s+\S+',r'\1 [REDACTED]',value)
  value=re.sub(r'\bhf_[A-Za-z0-9]{8,}\b','[REDACTED_HF_TOKEN]',value)
  value=re.sub(r'[\x00-\x08\x0b-\x1f\x7f]+','?',value)
  lines=[' '.join(line.split()) for line in value.splitlines()]
  important=[line for line in lines if re.search(
      r'(?i)(traceback|caused by|exception|error|request id|status code|response body)',line)]
  value=' | '.join(important) if important else ' '.join(lines)
  if not value:return None
  truncated=offset>0 or len(value)>1500
  prefix='[tail truncated] ' if truncated else ''
  available=1500-len(prefix)
  if len(value)>available:
    separator=' ... '
    first=(available-len(separator))//2
    value=value[:first]+separator+value[-(available-len(separator)-first):]
  return prefix+value

def guarded_runtime_failure(path,*,trainer_active,held,unit_active,claimed_active,
                            identity_ok,runtime_state,unit_failed):
  """Read the log only behind positive current-run inactivity and failure."""
  if (trainer_active or held or unit_active or claimed_active
      or not ((identity_ok and runtime_state=='FAILED') or unit_failed)):
    return None
  return bounded_runtime_failure(path)

def checkpoint_progress(root, run_id, profile, count):
  """Local committed optimizer evidence; never a cloud listing or upload percentage."""
  if root is None or not run_id or profile!='olmo3-7b-base-posttraining98k':return None
  # This pinned recipe checkpoints at these exact optimizer milestones.
  for step in (50,40,30,20,10):
    for index in range(count):
      path=root/'hf-publication'/f'recovery-step-{step}-process-{index:03d}.json'
      try:
        if path.resolve()!=path or path.stat().st_size>8192:continue
        value=json.loads(path.read_text())
        if not isinstance(value,dict):continue
        digest=value.pop('manifest_sha256',None)
        actual=__import__('hashlib').sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if (digest!=actual or value.get('run_id')!=run_id or value.get('profile')!=profile
            or value.get('optimizer_step')!=step or value.get('process_index')!=index
            or value.get('process_count')!=count or value.get('contains_optimizer_state') is not True
            or value.get('contains_model_state') is not True):continue
        return dict(completed=step,total=None,source='local-full-state-checkpoint',
                    lower_bound=True,process_index=index,source_manifest_sha256=value['source_manifest_sha256'])
      except (OSError,ValueError,KeyError,TypeError):continue
  return None

def bounded_publication_stage(path):
  """Read and validate one exact bounded stage receipt without a scan."""
  descriptor=None
  try:
    descriptor=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    metadata=os.fstat(descriptor)
    if (not stat.S_ISREG(metadata.st_mode) or metadata.st_size<=0
        or metadata.st_size>4096):return None
    raw=os.read(descriptor,4097)
  except OSError:return None
  finally:
    if descriptor is not None:os.close(descriptor)
  try:value=json.loads(raw.decode('utf-8'))
  except (UnicodeDecodeError,json.JSONDecodeError):return None
  stages={
    'INITIALIZATION_STARTED','REPOSITORY_VALIDATION_STARTED',
    'REPOSITORY_VALIDATION_COMPLETED','RECOVERY_VALIDATION_STARTED',
    'RECOVERY_VALIDATION_COMPLETED','MODEL_GATHER_STARTED','MODEL_GATHER_COMPLETED',
    'MODEL_SERIALIZATION_UPLOAD_STARTED','MODEL_SERIALIZATION_UPLOAD_COMPLETED',
    'METADATA_UPLOAD_STARTED','METADATA_UPLOAD_COMPLETED',
    'PUBLICATION_VERIFICATION_STARTED','PUBLICATION_VERIFICATION_COMPLETED',
  }
  observed=value.get('observed_at') if isinstance(value,dict) else None
  if (not isinstance(value,dict)
      or set(value)!={'version','run_id','profile','step','stage','observed_at'}
      or value.get('version')!=1 or value.get('run_id')!=run_id
      or value.get('profile')!=os.environ['JOBMAN_PROFILE']
      or type(value.get('step')) is not int or value['step']<0
      or value.get('stage') not in stages
      or type(observed) not in (int,float) or not math.isfinite(observed)
      or observed>time.time()+300):return None
  return value

# launch.sh binds SFT_HF_WORK_DIR to this exact TPU-local directory.  The
# publisher writes the marker only on JAX process 0; do not list or scan for it.
publication_failure=bounded_publication_failure(
    root/'hf-publication/PUBLICATION_FAILED.txt') if root else None
publication_stage=bounded_publication_stage(
    root/'hf-publication/PUBLICATION_STAGE.json') if root else None
trainer_needle=b'posttraining'+b'.sft.train'
trainer_active=False
for cmdline_path in Path('/proc').glob('[0-9]*/cmdline'):
    try:
      if cmdline_path.parent.name != str(os.getpid()) and trainer_needle in cmdline_path.read_bytes():
        trainer_active=True
        break
    except OSError:pass
unit_base=f"jobman-sft-{run_id}-{os.environ['JOBMAN_WORKER_INDEX']}" if run_id else ''
units=[unit_base+suffix for suffix in ('.scope','.service')] if unit_base else []
unit_active=any(subprocess.run(['systemctl','--user','is-active','--quiet',unit],
                               capture_output=True).returncode==0 for unit in units)
unit_failed=any(subprocess.run(['systemctl','--user','is-failed','--quiet',unit],
                               capture_output=True).returncode==0 for unit in units)

def claimed_process(unit_names):
  expected={b'SFT_RUN_ID':run_id.encode(),b'SFT_CLAIM_TOKEN':claim.encode()}
  launch_wandb={b'SFT_WANDB_ENABLED':b'1',b'SFT_WANDB_ENTITY':b'yec01764',
                b'SFT_WANDB_PROJECT':b'afterpretraining-sft',b'SFT_WANDB_MODE':b'online',
                b'SFT_WANDB_RUN_ID':run_id.encode()}
  trainer_wandb={b'WANDB_ENTITY':b'yec01764',b'WANDB_PROJECT':b'afterpretraining-sft',
                 b'WANDB_MODE':b'online',b'WANDB_RUN_ID':run_id.encode()}
  for unit_name in unit_names:
    result=subprocess.run(['systemctl','--user','show',unit_name,'--property=ControlGroup','--value'],
                          capture_output=True,text=True)
    cgroup=result.stdout.strip()
    if result.returncode or not cgroup.startswith('/'):
      continue
    cgroup_root=Path('/sys/fs/cgroup')/cgroup.lstrip('/')
    try:process_files=[cgroup_root/'cgroup.procs',*cgroup_root.glob('*/cgroup.procs')]
    except OSError:continue
    for process_file in process_files:
      try:pids=process_file.read_text().split()
      except OSError:continue
      for pid in pids:
        try:
          environ={part.split(b'=',1)[0]:part.split(b'=',1)[1]
                   for part in (Path('/proc')/pid/'environ').read_bytes().split(b'\0') if b'=' in part}
          command=(Path('/proc')/pid/'cmdline').read_bytes()
        except OSError:continue
        base_ok=all(environ.get(key)==value for key,value in expected.items())
        trainer_ok=(trainer_needle in command and
                    all(environ.get(key)==value for key,value in trainer_wandb.items()))
        launcher_ok=(b'data/sft_posttraining98k/launch.sh' in command and
                     all(environ.get(key)==value for key,value in launch_wandb.items()))
        if base_ok and (trainer_ok or launcher_ok):return True
  return False

claimed_active=bool(run_id and claim and claimed_process(units))
runtime_wandb=runtime.get('wandb')
if claimed_active and runtime_wandb is None:
  runtime_wandb={'enabled':True,'entity':'yec01764','project':'afterpretraining-sft',
                 'mode':'online','run_id':run_id}
linger=subprocess.run(['loginctl','show-user',os.environ.get('USER','rebecca'),
                       '--property=Linger','--value'],capture_output=True,text=True)
linger_enabled=linger.returncode==0 and linger.stdout.strip()=='yes'
devices=[path for path in glob.glob('/dev/vfio/*') if Path(path).name.isdigit()]
held=bool(devices and subprocess.run(['fuser',*devices],capture_output=True).returncode==0)
expected_local_devices=4 if expected_accelerator in ('v6e-32','v6e-64') else 8
accelerator=None
try:accelerator=md('instance/attributes/accelerator-type')
except Exception:pass
identity_ok=(runtime.get('run_id')==run_id and runtime.get('claim_token')==claim)
hf_resume=None
hf_recovery_error=None
training_lost=[item for item in lost_runs
               if not isinstance(item.get('failed_before_production'),dict)]
if not trainer_active and not held and training_lost:
  try:hf_resume=latest_hf_recovery_pointer(training_lost)
  except Exception as exc:hf_recovery_error=str(exc)[:500]
state='UNKNOWN'
if not trainer_active and not held and (not runtime or runtime.get('state') in {'FAILED','SUCCEEDED'} or unit_failed):state='ABSENT'
if claimed_active and identity_ok and runtime.get('state') in {'LAUNCHING','RUNNING'}:state='RUNNING'
if not trainer_active and not held and identity_ok and runtime.get('state')=='SUCCEEDED':state='SUCCEEDED'
# A stale RUNNING marker is not ownership.  Positive process, device, and
# scope idleness is sufficient to start the normal two-observation LOST
# transition, while a durable SUCCEEDED marker remains authoritative.
if (not trainer_active and not held and not unit_active and not claimed_active
    and runtime.get('state')!='SUCCEEDED'):
  state='ABSENT'
runtime_failure=guarded_runtime_failure(
    root/f"scope-{os.environ['JOBMAN_WORKER_INDEX']}.log" if root else Path('/nonexistent'),
    trainer_active=trainer_active,held=held,unit_active=unit_active,
    claimed_active=claimed_active,identity_ok=identity_ok,
    runtime_state=runtime.get('state'),unit_failed=unit_failed)
current_preflight_marker=bool(root and (root/'run/preflight-32k.json').is_file())
optimizer_progress=checkpoint_progress(root,run_id,os.environ['JOBMAN_PROFILE'],
                                      16 if expected_accelerator == 'v6e-64' and not os.environ.get('JOBMAN_TPU_PARTITION') else 8 if expected_accelerator in ('v6e-32','v6e-64') else 1) if identity_ok else None
failure_receipts=[]
failure_ambiguous=False
if not trainer_active and not held:
  candidates=lost_runs[-1:]
  if run_id and claim:candidates=[{'run_id':run_id,'claim_token':claim}]
  for lost in candidates:
    lost_root=runtime_base/lost['run_id']
    lost_marker=lost_root/'jobman-runtime.json'
    try:lost_runtime=json.loads(lost_marker.read_text())
    except Exception:continue
    lost_unit_base=f"jobman-sft-{lost['run_id']}-{os.environ['JOBMAN_WORKER_INDEX']}"
    lost_units=[lost_unit_base+suffix for suffix in ('.scope','.service')]
    lost_unit_failed=any(subprocess.run(['systemctl','--user','is-failed','--quiet',unit],
                                        capture_output=True).returncode==0 for unit in lost_units)
    lost_identity=(lost_runtime.get('run_id')==lost['run_id'] and
                   lost_runtime.get('claim_token')==lost['claim_token'] and
                   lost_runtime.get('worker_index')==int(os.environ['JOBMAN_WORKER_INDEX']))
    preflight_marker=(lost_root/'run/preflight-32k.json').is_file()
    phase=lost_runtime.get('phase')
    definitely_failed=lost_runtime.get('state')=='FAILED' or lost_unit_failed
    if lost_identity and definitely_failed and phase in {'STAGING','PREFLIGHT'} and not preflight_marker:
      receipt={'producer_run_id':lost['run_id'],'claim_token':lost['claim_token'],'phase':phase,
               'worker_index':int(os.environ['JOBMAN_WORKER_INDEX']),
               'failed_at':lost_runtime.get('observed_at'),'preflight_marker_present':False,
               'unit_failed':bool(lost_unit_failed)}
      payload=json.dumps(receipt,sort_keys=True,separators=(',',':')).encode()
      receipt['manifest_sha256']=__import__('hashlib').sha256(payload).hexdigest()
      failure_receipts.append(receipt)
    elif lost_identity and definitely_failed:
      failure_ambiguous=True
if len(failure_receipts)>1:failure_ambiguous=True
failure_receipt=failure_receipts[0] if len(failure_receipts)==1 and not failure_ambiguous else None
# Dashboard evidence is separate from the launcher's established decisions.
# This bounded root ownership check fails closed on every fuser diagnostic;
# missing devices or inaccessible ownership never become an empty PID list.
board_device_pids=None
try:
  if (len(devices)==expected_local_devices
      and all(stat.S_ISCHR(os.stat(path).st_mode) for path in devices)):
    ownership=subprocess.run(['sudo','-n','fuser',*sorted(devices)],
        capture_output=True,text=True,timeout=5)
    if (ownership.returncode==1 and not ownership.stdout.strip()
        and not ownership.stderr.strip()):
      board_device_pids=[]
    elif (ownership.returncode==0
          and re.fullmatch(r'(?:\s*[0-9]+)+\s*',ownership.stdout)):
      board_device_pids=sorted(set(map(int,ownership.stdout.split())))
except (OSError,subprocess.TimeoutExpired,ValueError):pass
try:board_boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
except OSError:board_boot_id=None
board_processes=[{'kind':'training-or-scope-present'}] if trainer_active or unit_active or claimed_active else []
value={'index':int(os.environ['JOBMAN_WORKER_INDEX']),'observed_at':time.time(),
       'instance_name':md('instance/name'),'zone':md('instance/zone').split('/')[-1],
       'accelerator':accelerator,'local_device_count':len(devices),
       'device_topology_ok':len(devices)==expected_local_devices,
       'runtime_base':str(runtime_base),
       'runtime_free_bytes':os.statvfs(runtime_base.parent).f_bavail*os.statvfs(runtime_base.parent).f_frsize,
       'linger_enabled':linger_enabled,
       'token_present':Path('/home/rebecca/.cache/huggingface/token').is_file() and
                       Path('/home/rebecca/.cache/huggingface/token').stat().st_size>0,
       'device_idle':not trainer_active and not held,
       'boot_id':board_boot_id,'processes':board_processes,'device_pids':board_device_pids,
       'assigned_work_active':claimed_active and identity_ok,
       'unit_active':unit_active,'unit_failed':unit_failed,'claim_token':runtime.get('claim_token'),
       'phase':runtime.get('phase'),'state':state,'completion':runtime.get('completion'),
       'optimizer_progress':optimizer_progress,
       'wandb':runtime_wandb,
       'log_tail':bounded_scope_log(root/f"scope-{os.environ['JOBMAN_WORKER_INDEX']}.log") if identity_ok and root else None,
       'publication_failure':publication_failure,
       'publication_stage':publication_stage,
       'runtime_failure':runtime_failure,
       'preflight_marker_present':current_preflight_marker,
       'resume':hf_resume,'hf_recovery_error':hf_recovery_error,
       'failed_before_production':failure_receipt,
       'preproduction_failure_ambiguous':failure_ambiguous}
print('JOBMAN_REMOTE_SFT_PROBE='+json.dumps(value,sort_keys=True,separators=(',',':')))
'''


def probe_worker(context: dict, index: int) -> dict:
    run = context.get("run") or {}
    env = {"JOBMAN_WORKER_INDEX": str(index), "JOBMAN_RUN_ID": str(run.get("run_id", "")),
           "JOBMAN_CLAIM_TOKEN": str(run.get("claim_token", "")),
           "JOBMAN_LOST_RUNS_JSON": canonical(context.get("lost_runs", [])),
           "JOBMAN_EXPECTED_ACCELERATOR": context["resource"]["accelerator"],
           "JOBMAN_EXPECTED_WORKERS": str(context["expected_workers"]),
           "JOBMAN_PROFILE": context["profile"],
           "JOBMAN_RECOVERY_REPO": context["recovery_repo"]}
    env["JOBMAN_RUNTIME_BASE"] = RUNTIME_BASE
    command = " ".join(f"{key}={shlex.quote(item)}" for key, item in env.items())
    command += " python3 -c " + shlex.quote(REMOTE_PROBE)
    output = gcloud(context, index, "ssh", "--command=" + command, timeout=90)
    try:
        payload = next(line.split("=", 1)[1] for line in output.splitlines()
                       if line.startswith("JOBMAN_REMOTE_SFT_PROBE="))
        value = json.loads(payload)
    except (StopIteration, ValueError) as exc:
        raise RuntimeError(f"worker {index} returned no exact probe") from exc
    if (value.get("index") != index or value.get("zone") != context["resource"]["zone"]
            or value.get("accelerator") not in (None, context["resource"]["accelerator"])
            or value.get("device_topology_ok") is not True
            or value.get("runtime_base") != RUNTIME_BASE
            or type(value.get("runtime_free_bytes")) is not int
            or type(value.get("linger_enabled")) is not bool
            or type(value.get("token_present")) is not bool
            or (run and value.get("state") == "RUNNING"
                and value.get("wandb") != {
                    **WANDB, "run_id": run.get("run_id")
                })
            or (value.get("publication_failure") is not None
                and (not isinstance(value.get("publication_failure"), str)
                     or not 0 < len(value["publication_failure"]) <= 1000))
            or (value.get("publication_stage") is not None
                and (not isinstance(value.get("publication_stage"), dict)
                     or set(value["publication_stage"]) != {
                         "version", "run_id", "profile", "step", "stage", "observed_at"}
                     or value["publication_stage"].get("version") != 1
                     or value["publication_stage"].get("run_id") != run.get("run_id")
                     or value["publication_stage"].get("profile") != context["profile"]
                     or type(value["publication_stage"].get("step")) is not int
                     or value["publication_stage"]["step"] < 0
                     or value["publication_stage"].get("stage") not in PUBLICATION_STAGES
                     or type(value["publication_stage"].get("observed_at")) not in (int, float)
                     or not math.isfinite(value["publication_stage"]["observed_at"])
                     or value["publication_stage"]["observed_at"] > time.time() + 300))
            or (value.get("runtime_failure") is not None
                and (not isinstance(value.get("runtime_failure"), str)
                     or not 0 < len(value["runtime_failure"]) <= 1500))
            or not re.fullmatch(r"[a-z][a-z0-9-]{2,62}", str(value.get("instance_name", "")))):
        raise RuntimeError(f"worker {index} metadata identity mismatch")
    return value


def probe(context: dict) -> dict:
    with ThreadPoolExecutor(max_workers=context["expected_workers"]) as pool:
        workers = list(pool.map(lambda index: probe_worker(context, index), range(context["expected_workers"])))
    states = {worker["state"] for worker in workers}
    state = states.pop() if len(states) == 1 else "UNKNOWN"
    phases = {worker.get("phase") for worker in workers if worker.get("phase")}
    runtime_phase = phases.pop() if len(phases) == 1 else "MIXED" if phases else None
    completion = workers[0].get("completion") if state == "SUCCEEDED" else None
    failures = [worker.get("failed_before_production") for worker in workers]
    ambiguous = any(worker.get("preproduction_failure_ambiguous") for worker in workers)
    recovery_errors = [worker.get("hf_recovery_error") for worker in workers
                       if worker.get("hf_recovery_error")]
    publication_failures = sorted({worker["publication_failure"] for worker in workers
                                   if isinstance(worker.get("publication_failure"), str)
                                   and worker["publication_failure"]})
    publication_failure = "; ".join(publication_failures)[:1000] or None
    runtime_failures = sorted({worker["runtime_failure"] for worker in workers
                               if isinstance(worker.get("runtime_failure"), str)
                               and worker["runtime_failure"]})
    runtime_failure = "; ".join(runtime_failures)
    if len(runtime_failure) > 1500:
        runtime_failure = runtime_failure[:1488] + " [truncated]"
    runtime_failure = runtime_failure or None
    stage_workers = [(worker["index"], worker["publication_stage"])
                     for worker in workers if isinstance(worker.get("publication_stage"), dict)]
    distinct_stages = {canonical(stage) for _, stage in stage_workers}
    publication_stage = None
    if len(distinct_stages) == 1:
        publication_stage = stage_workers[0][1]
    elif stage_workers:
        publication_stage = {
            "version": 1,
            "run_id": (context.get("run") or {}).get("run_id"),
            "profile": context["profile"],
            "stage": "MIXED",
            "observed_at": max(stage["observed_at"] for _, stage in stage_workers),
            "workers": [{"index": index, "step": stage["step"],
                         "stage": stage["stage"], "observed_at": stage["observed_at"]}
                        for index, stage in stage_workers],
        }
    resumes = [worker.get("resume") for worker in workers]
    resume = None
    if recovery_errors:
        ambiguous = True
    elif any(item is not None for item in resumes):
        if all(isinstance(item, dict) for item in resumes) and len({canonical(item) for item in resumes}) == 1:
            resume = resumes[0]
        else:
            ambiguous = True
    failed_before_production = None
    if all(isinstance(item, dict) for item in failures) and not ambiguous:
        identities = {(item["producer_run_id"], item["claim_token"], item["phase"],
                       item["preflight_marker_present"]) for item in failures}
        if len(identities) == 1:
            producer, failed_claim, phase, marker_present = identities.pop()
            failed_before_production = {
                "producer_run_id": producer, "claim_token": failed_claim, "phase": phase,
                "preflight_marker_present": marker_present, "worker_count": len(workers),
                "worker_receipt_sha256": [item["manifest_sha256"] for item in failures],
            }
            failed_before_production["manifest_sha256"] = canonical_sha256(failed_before_production)
        else:
            ambiguous = True
    elif any(item is not None for item in failures):
        ambiguous = True
    # Older launchers wrote the collective preflight marker only on JAX
    # process 0's host-local filesystem.  Process 0 then entered TRAINING
    # while every other launch shell failed its local marker assertion.  This
    # exact signature is safely retryable from step zero only after a fresh
    # all-worker probe proves every process, scope, and TPU device idle.
    marker_workers = [worker["index"] for worker in workers
                      if worker.get("preflight_marker_present") is True]
    phases_seen = {worker.get("phase") for worker in workers}
    current_run = context.get("run") or {}
    marker_skew = (
        failed_before_production is None
        and current_run.get("run_id")
        and not recovery_errors
        and all(item is None for item in resumes)
        and all(worker.get("state") == "ABSENT"
                and worker.get("device_idle") is True
                and worker.get("assigned_work_active") is False
                and worker.get("unit_active") is False
                and worker.get("claim_token") == current_run.get("claim_token")
                and type(worker.get("preflight_marker_present")) is bool
                for worker in workers)
        and phases_seen == {"PREFLIGHT", "TRAINING"}
        and 0 < len(marker_workers) < len(workers)
    )
    if marker_skew:
        evidence = [{
            "index": worker["index"],
            "claim_token": worker["claim_token"],
            "phase": worker["phase"],
            "preflight_marker_present": worker["preflight_marker_present"],
            "device_idle": worker["device_idle"],
            "assigned_work_active": worker["assigned_work_active"],
            "unit_active": worker["unit_active"],
        } for worker in workers]
        failed_before_production = {
            "producer_run_id": current_run["run_id"],
            "claim_token": current_run["claim_token"],
            "phase": "PREFLIGHT",
            # Cluster-wide production preflight was incomplete even though
            # the coordinator's local marker existed.
            "preflight_marker_present": False,
            "failure_kind": "multihost-local-preflight-marker-skew",
            "marker_present_workers": marker_workers,
            "worker_count": len(workers),
            "worker_receipt_sha256": [canonical_sha256(item) for item in evidence],
        }
        failed_before_production["manifest_sha256"] = canonical_sha256(
            failed_before_production
        )
        ambiguous = False
        state = "ABSENT"
    # Once the exact marker-skew receipt has been committed to a LOST run, a
    # pre-claim probe has no current run identity and must not try to infer the
    # same event again from stale host-local markers.  Reuse only that hashed,
    # context-validated receipt and only behind a new positive all-worker idle
    # barrier.  resume_from_probe performs the final producer/count/hash checks.
    persisted_failure = (
        context.get("lost_runs", [{}])[-1].get("failed_before_production")
        if context.get("lost_runs") else None
    )
    persisted_marker_skew = (
        isinstance(persisted_failure, dict)
        and persisted_failure.get("failure_kind")
            == "multihost-local-preflight-marker-skew"
    )
    all_workers_idle = all(
        worker.get("state") == "ABSENT"
        and worker.get("device_idle") is True
        and worker.get("assigned_work_active") is False
        and worker.get("unit_active") is False
        for worker in workers
    )
    if (not current_run and persisted_marker_skew and all_workers_idle
            and not recovery_errors and all(item is None for item in resumes)):
        failed_before_production = persisted_failure
        ambiguous = False
        state = "ABSENT"
    if (failed_before_production is None and not ambiguous and state == "ABSENT"
            and context.get("lost_runs")):
        failed_before_production = context["lost_runs"][-1].get("failed_before_production")
    optimizer_progress = aggregate_optimizer_progress(workers, context["expected_workers"])
    return {
        "contract": CONTRACT, "resource": context["resource"], "transport": "direct-hugging-face",
        "gcs_access": False, "normalization": "none", "dataset": DATASET,
        "state": state, "observed_at": time.time(), "workers": workers,
        "runtime_phase": runtime_phase,
        "progress": optimizer_progress,
        "claim_token": (context.get("run") or {}).get("claim_token"), "completion": completion,
        "resume": resume,
        "hf_recovery_error": "; ".join(sorted(set(recovery_errors)))[:1000] or None,
        "publication_failure": publication_failure,
        "publication_stage": publication_stage,
        "runtime_failure": runtime_failure,
        "failed_before_production": failed_before_production,
        "preproduction_failure_ambiguous": ambiguous,
    }


def aggregate_optimizer_progress(workers, expected_workers):
    records = [w.get('optimizer_progress') for w in workers]
    if (len(records) != expected_workers or not all(isinstance(r,dict) for r in records)
            or any(type(r.get('completed')) is not int or r['completed'] < 0 for r in records)
            or {r.get('process_index') for r in records} != set(range(expected_workers))
            or len({r.get('source_manifest_sha256') for r in records}) != 1):
        return None
    return dict(completed=min(r['completed'] for r in records), total=None,
                source='all-worker-local-full-state-checkpoints', lower_bound=True)


def build_capsule(destination: Path) -> tuple[str, str]:
    result = subprocess.run(
        ["python3", str(CAPSULE_BUILDER), "--repo-root", str(REPO_ROOT), "--output", str(destination)],
        capture_output=True, text=True, timeout=20,
    )
    if result.returncode:
        raise RuntimeError("source capsule build failed: " + result.stderr[-800:])
    receipt = json.loads(result.stdout.strip().splitlines()[-1])
    if receipt.get("sha256") != sha256(destination):
        raise RuntimeError("source capsule changed after deterministic build")
    return receipt["sha256"], receipt["source_manifest_sha256"]


def stage_worker(context: dict, worker: dict, capsule: Path, capsule_sha: str,
                 source_manifest_sha: str, controller_token: Path,
                 controller_wandb: Path | None = None) -> None:
    controller_wandb = controller_wandb or validate_controller_wandb()
    index = worker["index"]
    run_id = context["run"]["run_id"]
    remote = f"{REMOTE_BASE}/{run_id}/worker-{index}"
    make = f"umask 077; test ! -e {shlex.quote(remote)}; mkdir -p {shlex.quote(remote)}"
    gcloud(context, index, "ssh", "--command=" + make, timeout=45)
    gcloud(context, index, "scp", str(capsule), context["resource"]["tpu_name"] + ":" + remote + "/",
           timeout=60)
    remote_token = remote + "/hf-token.partial"
    gcloud(context, index, "scp", str(controller_token),
           context["resource"]["tpu_name"] + ":" + remote_token, timeout=45)
    remote_wandb = remote + "/wandb-netrc"
    gcloud(context, index, "scp", str(controller_wandb),
           context["resource"]["tpu_name"] + ":" + remote_wandb, timeout=45)
    secure_token = (
        f"set -euo pipefail; umask 077; chmod 600 {shlex.quote(remote_token)}; "
        f"mkdir -p {shlex.quote(str(Path(HF_TOKEN_FILE).parent))}; "
        f"if test -f {shlex.quote(HF_TOKEN_FILE)} && "
        f"cmp -s {shlex.quote(remote_token)} {shlex.quote(HF_TOKEN_FILE)}; then "
        f"rm -f {shlex.quote(remote_token)}; else "
        f"install -m 600 {shlex.quote(remote_token)} {shlex.quote(HF_TOKEN_FILE)}; "
        f"rm -f {shlex.quote(remote_token)}; fi; "
        f"test \"$(stat -c %a {shlex.quote(HF_TOKEN_FILE)})\" = 600; "
        f"test -s {shlex.quote(HF_TOKEN_FILE)}"
    )
    gcloud(context, index, "ssh", "--command=" + secure_token, timeout=45)
    secure_wandb = (
        f"set -euo pipefail; chmod 600 {shlex.quote(remote_wandb)}; "
        f"test \"$(stat -c %a {shlex.quote(remote_wandb)})\" = 600; "
        f"test -s {shlex.quote(remote_wandb)}"
    )
    gcloud(context, index, "ssh", "--command=" + secure_wandb, timeout=45)
    remote_capsule = remote + "/" + capsule.name
    extract = (
        "import hashlib,json,tarfile;from pathlib import Path;"
        f"a=Path({remote_capsule!r});assert hashlib.sha256(a.read_bytes()).hexdigest()=={capsule_sha!r};"
        "t=tarfile.open(a);m=t.getmembers();"
        "assert m and all(not x.name.startswith('/') and '..' not in Path(x.name).parts and (x.isfile() or x.isdir()) for x in m);"
        f"t.extractall({(remote + '/repo')!r});t.close();"
        f"v=json.loads(Path({(remote + '/repo/source-manifest.json')!r}).read_text());"
        f"assert v['manifest_sha256']=={source_manifest_sha!r}"
    )
    gcloud(context, index, "ssh", "--command=python3 -c " + shlex.quote(extract), timeout=45)


def launch_worker(context: dict, worker: dict, worker_names: str, capsule_sha: str) -> None:
    index = worker["index"]
    run = context["run"]
    remote = f"{REMOTE_BASE}/{run['run_id']}/worker-{index}/repo"
    env = {
        "EXPECTED_ZONE": context["resource"]["zone"],
        "EXPECTED_ACCELERATOR_TYPE": context["resource"]["accelerator"],
        "EXPECTED_WORKER_NAMES_CSV": worker_names,
        "CODE_ROOT": remote,
        "SOURCE_MANIFEST": remote + "/source-manifest.json",
        "HF_TOKEN_FILE": HF_TOKEN_FILE,
        "SFT_PROFILE": context["profile"],
        "SFT_RUN_ID": run["run_id"],
        "HF_PUBLIC_MODEL_REPO": context["final_repo"],
        "HF_PRIVATE_RECOVERY_REPO": context["recovery_repo"],
        "SFT_RESUME_JSON": canonical(context["resume"]),
        "SFT_CLAIM_TOKEN": run["claim_token"],
        "SFT_WORKER_INDEX": str(index),
        "SFT_LAUNCHER_SHA256": context["launcher_sha256"],
        "SFT_SOURCE_CAPSULE_SHA256": capsule_sha,
        "SFT_LOCAL_ROOT": f"{RUNTIME_BASE}/{run['run_id']}",
        "SFT_WANDB_ENABLED": "1",
        "SFT_WANDB_ENTITY": context["wandb"]["entity"],
        "SFT_WANDB_PROJECT": context["wandb"]["project"],
        "SFT_WANDB_MODE": context["wandb"]["mode"],
        "SFT_WANDB_RUN_ID": run["run_id"],
        "SFT_WANDB_NETRC_FILE": f"{REMOTE_BASE}/{run['run_id']}/worker-{index}/wandb-netrc",
    }
    env.update(partition_environment(context["resource"],index))
    unit = f"jobman-sft-{run['run_id']}-{index}"
    properties = " ".join("--setenv=" + shlex.quote(key + "=" + item) for key, item in env.items())
    marker = f"{RUNTIME_BASE}/{run['run_id']}/jobman-runtime.json"
    scope_log = f"{RUNTIME_BASE}/{run['run_id']}/scope-{index}.log"
    marker_value = {"version": 1, "state": "LAUNCHING", "run_id": run["run_id"],
                    "claim_token": run["claim_token"], "worker_index": index,
                    "profile": context["profile"], "final_repo": context["final_repo"],
                    "launcher_sha256": context["launcher_sha256"], "phase": "STAGING",
                    "wandb": {**WANDB, "run_id": run["run_id"]},
                    "observed_at": time.time()}
    marker_script = ("import json,os;from pathlib import Path;"
                     f"p=Path({marker!r});p.parent.mkdir(parents=True,exist_ok=True);"
                     f"q=p.with_suffix('.launching.tmp');q.write_text({(canonical(marker_value) + chr(10))!r});"
                     "os.replace(q,p)")
    # libtpu aborts during device discovery inside a transient user service on
    # Cloud TPU VMs, while the exact same process succeeds in a transient
    # scope.  Detach the scope launcher from SSH with setsid; the controller's
    # immediate probe still requires both the exact runtime identity and an
    # active scope/process before accepting the claim.
    command = (f"set -euo pipefail; umask 077; test -s {shlex.quote(HF_TOKEN_FILE)}; "
               "test \"$(id -un)\" = rebecca; sudo loginctl enable-linger rebecca; "
               "test \"$(loginctl show-user rebecca --property=Linger --value)\" = yes; "
               f"python3 -c {shlex.quote(marker_script)}; "
               f"mkdir -p {shlex.quote(str(Path(scope_log).parent))}; "
               f"setsid --fork systemd-run --user --scope --collect --unit={shlex.quote(unit)} "
               f"{properties} bash {shlex.quote(remote + '/data/sft_posttraining98k/launch.sh')} "
               f">>{shlex.quote(scope_log)} 2>&1 </dev/null")
    gcloud(context, index, "ssh", "--command=" + command, timeout=45)


def validate_launch_capacity(observation: dict) -> None:
    """Reject missing/insufficient per-worker disk evidence before claiming work."""
    workers = observation.get("workers")
    if not isinstance(workers, list) or not workers:
        raise RuntimeError("SFT launch lacks per-worker disk capacity evidence")
    insufficient = []
    for worker in workers:
        free = worker.get("runtime_free_bytes")
        if type(free) is not int or free < 0:
            raise RuntimeError(f"SFT worker {worker.get('index')} lacks valid disk capacity evidence")
        if free < MIN_RUNTIME_FREE_BYTES:
            insufficient.append(f"worker {worker.get('index')}: {free / 1024**3:.1f} GiB free")
    if insufficient:
        raise RuntimeError("TPU root disk lacks the required 32 GiB launch reserve ("
                           + "; ".join(insufficient) + ")")


def launch(context: dict) -> dict:
    controller_token = validate_controller_token()
    controller_wandb = validate_controller_wandb()
    fresh = probe(context)
    if fresh["state"] != "ABSENT" or any(not worker["device_idle"] for worker in fresh["workers"]):
        raise RuntimeError("fresh all-worker TPU probe is not idle")
    validate_launch_capacity(fresh)
    retry_receipt = context.get("resume", {}).get("failed_before_production")
    if retry_receipt is not None and fresh.get("failed_before_production") != retry_receipt:
        raise RuntimeError("failed-before-production retry receipt changed before launch")
    if (context.get("resume", {}).get("mode") == "huggingface"
            and fresh.get("resume") != context["resume"]):
        raise RuntimeError("exact Hugging Face recovery receipt changed before launch")
    with tempfile.TemporaryDirectory(prefix="posttraining98k-sft-") as temporary:
        capsule = Path(temporary) / "source.tar.gz"
        capsule_sha, source_manifest_sha = build_capsule(capsule)
        with ThreadPoolExecutor(max_workers=context["expected_workers"]) as pool:
            list(pool.map(lambda worker: stage_worker(
                context, worker, capsule, capsule_sha, source_manifest_sha,
                controller_token, controller_wandb
            ), fresh["workers"]))
        names = ",".join(worker["instance_name"] for worker in fresh["workers"])
        with ThreadPoolExecutor(max_workers=context["expected_workers"]) as pool:
            list(pool.map(lambda worker: launch_worker(context, worker, names, capsule_sha), fresh["workers"]))
        running = None
        for attempt in range(3):
            running = probe(context)
            if (running["state"] == "RUNNING"
                    and all(worker.get("assigned_work_active") and worker.get("token_present")
                            and worker.get("linger_enabled")
                            for worker in running["workers"])):
                break
            if attempt < 2:
                time.sleep(2)
        if (running is None or running["state"] != "RUNNING"
                or any(not worker.get("assigned_work_active") or not worker.get("token_present")
                       or not worker.get("linger_enabled")
                       for worker in running["workers"])):
            raise RuntimeError("not every worker proved the exact claimed systemd workload RUNNING")
    return {
        "contract": CONTRACT, "claim_token": context["run"]["claim_token"],
        "launcher_sha256": context["launcher_sha256"], "transport": "direct-hugging-face",
        "gcs_access": False, "normalization": "none", "accepted": True,
        "workers": context["expected_workers"], "source_manifest_sha256": source_manifest_sha,
        "source_capsule_sha256": capsule_sha, "wandb": WANDB,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("probe", "launch"))
    parser.add_argument("--context-json", required=True)
    args = parser.parse_args()
    context = validate_context(args.context_json, args.phase)
    if args.phase == "probe":
        print("JOBMAN_SFT_PROBE=" + canonical(probe(context)))
    else:
        print("JOBMAN_SFT_LAUNCH=" + canonical(launch(context)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
