"""Fail-closed recovery adapter for the PostTraining9.8k SFT runs.

This module owns workload claims, not TPU lifecycle.  It never creates,
deletes, stops, or reconfigures a TPU and it has no Cloud Storage transport.
The trusted launcher must download models/data directly from Hugging Face to
TPU-local disks and publish resumable/final checkpoints directly to Hugging
Face.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
import re
import stat
import subprocess
import sys
import time

from jobman.board import build_snapshot, load_registry
from jobman.external import ExternalRuns
from jobman.board_inspection import capture_worker_inspection
from jobman.board_observations import begin_worker_observation, publish_worker_observations
from launch_posttraining98k_sft import (validate_launch_capacity, partition_workers, partition_node,
    physical_worker, logical_accelerator, claim_placement)
from sft_assignment_policy import (
    GEMMA_EXPERIMENT, GEMMA_IT_EXPERIMENT, OLMO_EXPERIMENT, RESOURCE_ASSIGNMENTS,
    effective_assignments,
)


HERE = Path(__file__).resolve().parent
LAUNCHER = HERE / "launch_posttraining98k_sft.py"
CONTRACT = "posttraining98k-sft-direct-hf-v1"
SHARD = "full-mixture-seed0-fresh-20260907"
OLMO_FRESH_RESOURCE = "suspended-refresh-east5b-v6e32-x3-20260905-r1:2"
GEMMA_WANDB_SHARD = "full-mixture-seed0-wandb-r4"
GEMMA_IT_SHARD = "full-mixture-seed0-it-smallbatch-v1"
WANDB = {
    "enabled": True,
    "entity": "yec01764",
    "project": "afterpretraining-sft",
    "mode": "online",
}
ACTIVE = {"LAUNCHING", "RUNNING", "UNKNOWN"}
PROBE_MAX_AGE = 120
LAUNCH_DEADLINE_SECONDS = 600
# The initial service-context failures and successive immutable mesh
# preflights each produced valid pre-production receipts on the same healthy
# TPU.  Allow one fenced attempt for concrete-shape-safe FSDP=8/SP=2 plus the
# smaller LM-head chunk, then quarantine normally.
MAX_PREPRODUCTION_FAILURES_PER_RESOURCE = 6
DATASET_REPO = "dureduck/PostTraining9.8k"
DATASET_REVISION = "e714a7fec65d4548650cffe42fc5177fd266684f"
DATASET_PARQUET_SHA256 = "944e5d13bd07051965a23a40413f8f6ba1b13a80341ed1ce5505e5389806b469"

SPECS = {
    OLMO_EXPERIMENT: {
        "profile": "olmo3-7b-base-posttraining98k-think-recipe",
        "accelerator": "v6e-32",
        "workers": 8,
        "model_repo": "allenai/Olmo-3-1025-7B",
        "model_revision": "a81bae42db3975be1671e27b9c9a56da1a9f980f",
        "final_repo": "dureduck/Olmo-3-1025-7B-PostTraining9.8K-SFT",
    },
    GEMMA_EXPERIMENT: {
        "profile": "gemma3-1b-pt-posttraining98k",
        "accelerator": "v6e-8",
        "workers": 1,
        "model_repo": "google/gemma-3-1b-pt",
        "model_revision": "fcf18a2a879aab110ca39f8bffbccd5d49d8eb29",
        "final_repo": "dureduck/gemma-3-1b-pt-PostTraining9.8K-SFT",
    },
    GEMMA_IT_EXPERIMENT: {
        "profile": "gemma3-1b-it-posttraining98k-smallbatch",
        "accelerator": "v6e-8",
        "workers": 1,
        "model_repo": "google/gemma-3-1b-it",
        "model_revision": "dcc83ea841ab6100d6b47a070329e1ba4cf78752",
        "final_repo": "dureduck/gemma-3-1b-it-PostTraining9.8K-SFT-SmallBatch",
    },
}


SPECS['gemma3-1b-pt-posttraining98k-batch16-sft-20260907'] = dict(SPECS[GEMMA_EXPERIMENT], profile='gemma3-1b-pt-posttraining98k-batch16', final_repo='dureduck/gemma-3-1b-pt-PostTraining9.8K-SFT-Batch16')


def shard_for(experiment_id: str) -> str:
    if experiment_id == OLMO_EXPERIMENT:
        return "full-mixture-think-recipe-fresh-20260909-selected32"
    if experiment_id == GEMMA_EXPERIMENT:
        return GEMMA_WANDB_SHARD
    if experiment_id == GEMMA_IT_EXPERIMENT:
        return GEMMA_IT_SHARD
    return SHARD


class Blocked(RuntimeError):
    pass


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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


def _contains_forbidden_transport(value) -> bool:
    """Reject storage URLs/transport declarations in trusted-script output."""
    if isinstance(value, str):
        return value.lower().startswith("gs://")
    if isinstance(value, list):
        return any(_contains_forbidden_transport(item) for item in value)
    if isinstance(value, dict):
        return any(str(key).lower() in {"gcs", "bucket", "cloud_storage"}
                   or _contains_forbidden_transport(item)
                   for key, item in value.items())
    return False


def capability(resource: dict) -> tuple[str | None, str | None]:
    """Return an autolaunch adapter only for an explicitly validated shape."""
    experiment_id = resource.get("experiment_id")
    spec = SPECS.get(experiment_id)
    if spec is None:
        return None, "This adapter does not own the assigned experiment."
    if resource.get("project") != "vision-mix":
        return None, "SFT recovery is restricted to the vision-mix project."
    accelerator = logical_accelerator(resource)
    if accelerator == "v5p-8":
        return None, (
            "v5p-8 capacity is retained for the experiment, but exact model, "
            "mesh, memory, and launcher preflight is not validated; it will not autolaunch."
        )
    if accelerator != spec["accelerator"]:
        return None, (
            f"{experiment_id} autolaunch requires exactly {spec['accelerator']}; "
            "capacity is preserved."
        )
    return "posttraining98k-sft", None


def inventory(database) -> dict[str, dict]:
    """Resolve the authoritative handoff against a new Jobman snapshot.

    Board YAML remains the human-readable view, while the narrow policy keeps
    an old editor buffer from handing these exact resources back to inference.
    """
    snapshot = build_snapshot(database, load_registry(database.root / "control-board.yaml"))
    queues = {queue["name"]: queue for queue in snapshot["queues"]}
    resources = {resource["resource_id"]: resource for resource in snapshot["resources"]}
    hold_jobs = {
        job["job_id"]
        for experiment in snapshot["experiments"]
        for job in experiment["jobs"]
        if job["role"] == "CAPACITY_REQUEST"
    }
    lifecycles = database.experiment_states()
    result = {}
    for resource_id, experiment_id in effective_assignments(database).items():
        resource = resources.get(resource_id)
        if resource is None:
            continue
        queue = queues[resource["queue"]]
        state = lifecycles.get(experiment_id)
        result[resource_id] = dict(
            resource,
            experiment_id=experiment_id,
            lifecycle=state["lifecycle"] if state is not None else "ACTIVE",
            project=queue["project"],
            zone=queue["zone"],
            capacity_hold=resource.get("job_id") in hold_jobs,
        )
    from olmo_v6e64_partitions import overlay_inventory
    return overlay_inventory(database, snapshot, result)


def _identity(resource: dict) -> dict:
    return {key: resource.get(key) for key in (
        "resource_id", "tpu_name", "project", "zone", "accelerator", "experiment_id", "partition"
    )}


class Adapter:
    def __init__(self, database, *, launcher: Path = LAUNCHER, now=time.time):
        self.db = database
        self.launcher = Path(launcher).resolve()
        self.now = now
        self.root = database.root / "sft-recovery" / "runs"

    def trusted_launcher(self) -> tuple[Path, str]:
        """Bind dispatch to one small controller-user-owned, immutable payload."""
        try:
            original = Path(os.path.abspath(self.launcher))
            if original.is_symlink() or original.resolve() != self.launcher:
                raise Blocked("SFT launcher must be a non-symlink exact path")
            info = self.launcher.stat()
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
                raise Blocked("SFT launcher must be a controller-user-owned regular file")
            if info.st_mode & stat.S_IWOTH:
                raise Blocked("SFT launcher must not be world writable")
            if info.st_size <= 0 or info.st_size > 2 * 1024 * 1024:
                raise Blocked("SFT launcher has an invalid size")
            data = self.launcher.read_bytes()
            if len(data) != info.st_size:
                raise Blocked("SFT launcher changed while being read")
            return self.launcher, sha256(data)
        except Blocked:
            raise
        except OSError as exc:
            raise Blocked("Validated SFT deploy/launch script is absent: " + str(exc)) from exc

    def guard(self, resource: dict, run: dict | None = None) -> dict:
        current = inventory(self.db).get(resource["resource_id"])
        if current is None or _identity(current) != _identity(resource):
            raise Blocked("SFT assignment or exact TPU identity changed")
        if current.get("lifecycle") != "ACTIVE":
            raise Blocked("SFT experiment is not ACTIVE")
        if not current.get("capacity_hold") or current.get("job_status") != "RUNNING":
            raise Blocked("Capacity-hold job is not RUNNING; TPU capacity is preserved")
        stored = self.db.resource_observation_identity(resource["resource_id"])
        if stored is None or any(stored.get(key) != resource.get(key)
                                 for key in ("tpu_name", "project", "zone", "accelerator")):
            raise Blocked("Jobman queue/resource identity changed")
        if run is not None:
            owners = [row for row in ExternalRuns(self.db).rows(resource["experiment_id"])
                      if row["claim_token"] == run["claim_token"] and row["state"] in ACTIVE]
            if (len(owners) != 1 or owners[0]["resource_id"] != resource["resource_id"]
                    or owners[0]["tpu_name"] != resource["tpu_name"]
                    or owners[0]["zone"] != resource["zone"]
                    or owners[0]["shard_id"] != shard_for(resource["experiment_id"])):
                raise Blocked("External SFT ownership changed")
        return current

    def cloud(self, resource: dict) -> dict:
        """Perform an uncached exact node describe; errors never imply absence."""
        name, zone, project = (resource[key] for key in ("tpu_name", "zone", "project"))
        if (project != "vision-mix" or not re.fullmatch(r"[a-z][a-z0-9-]+", name or "")
                or not re.fullmatch(r"[a-z]+-[a-z]+\d+-[a-z]", zone or "")):
            raise Blocked("Invalid SFT TPU identity")
        result = subprocess.run(
            ["gcloud", "compute", "tpus", "tpu-vm", "describe", name,
             "--project=vision-mix", "--zone=" + zone, "--format=json"],
            capture_output=True, text=True, timeout=40,
        )
        node = f"projects/vision-mix/locations/{zone}/nodes/{name}"
        if result.returncode:
            explicit = (
                "(gcloud.compute.tpus.tpu-vm.describe) NOT_FOUND:" in result.stderr
                and re.search(re.escape(node) + r"(?:[^a-zA-Z0-9-]|$)", result.stderr)
            )
            if explicit:
                return {"state": "NOT_FOUND", "observed_at": self.now()}
            raise Blocked("Fresh exact Cloud TPU observation failed: " + result.stderr[-800:])
        try:
            value = json.loads(result.stdout)
            full_name = value["name"]
            if full_name != name and not re.fullmatch(
                    r"projects/(?:vision-mix|\d+)/locations/" + re.escape(zone)
                    + r"/nodes/" + re.escape(name), full_name):
                raise Blocked("Fresh Cloud TPU identity does not match the assigned node")
            if value.get("acceleratorType") != resource["accelerator"]:
                raise Blocked("Fresh Cloud TPU accelerator does not match the assigned resource")
            value = partition_node(resource,value)
            expected_workers = SPECS[resource["experiment_id"]]["workers"]
            endpoints = value.get("networkEndpoints") or []
            if value.get("state") == "READY" and len(endpoints) != expected_workers:
                raise Blocked("READY TPU has an unexpected worker topology")
            return {
                "state": value.get("state", "UNKNOWN"),
                "health": value.get("health"),
                "workers": len(endpoints),
                "observed_at": self.now(),
            }
        except Blocked:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise Blocked("Fresh Cloud TPU response is malformed") from exc

    def _context(self, resource: dict, run: dict | None, history: list[dict],
                 *, launcher_sha256: str, deadline: float | None = None) -> dict:
        spec = SPECS[resource["experiment_id"]]
        context = {
            "version": 1,
            "contract": CONTRACT,
            "launcher_sha256": launcher_sha256,
            "experiment_id": resource["experiment_id"],
            "shard_id": shard_for(resource["experiment_id"]),
            "profile": spec["profile"],
            "resource": _identity(resource),
            "expected_workers": spec["workers"],
            "model": {"repo_id": spec["model_repo"], "revision": spec["model_revision"]},
            "dataset": {"repo_id": DATASET_REPO, "revision": DATASET_REVISION,
                        "parquet_sha256": DATASET_PARQUET_SHA256},
            "transport": "direct-hugging-face",
            "gcs_access": False,
            "normalization": "none",
            "wandb": WANDB,
            "final_repo": spec["final_repo"],
            "recovery_repo": spec["final_repo"] + "-full-state-recovery",
            "run": None if run is None else {key: run[key] for key in (
                "run_id", "claim_token", "resource_id", "tpu_name", "zone", "created_at"
            )},
            "lost_run_ids": [row["run_id"] for row in history if row["state"] == "LOST"],
            "lost_runs": [self._lost_context_row(row) for row in history if row["state"] == "LOST"],
        }
        if deadline is not None:
            context["deadline"] = deadline
        return context

    def _invoke(self, phase: str, context: dict, *, launcher: Path) -> dict:
        if _contains_forbidden_transport(context):
            raise Blocked("SFT launch context contains a prohibited storage transport")
        result = subprocess.run(
            [sys.executable, str(launcher), "--phase", phase,
             "--context-json", canonical(context).decode()],
            capture_output=True, text=True, timeout=120 if phase == "probe" else 600,
        )
        if result.returncode:
            raise Blocked(f"SFT launcher {phase} failed: " + result.stderr[-1000:])
        prefix = "JOBMAN_SFT_PROBE=" if phase == "probe" else "JOBMAN_SFT_LAUNCH="
        try:
            payload = json.loads(next(line[len(prefix):] for line in result.stdout.splitlines()
                                      if line.startswith(prefix)))
        except (StopIteration, TypeError, ValueError) as exc:
            raise Blocked(f"SFT launcher {phase} returned no exact receipt") from exc
        if _contains_forbidden_transport(payload):
            raise Blocked("SFT launcher receipt contains a prohibited storage transport")
        return payload

    def probe(self, resource: dict, *, run: dict | None = None,
              history: list[dict] | None = None, launcher: Path | None = None,
              launcher_sha256: str | None = None, require_idle: bool = True,
              handoff_checkpoint: bool = False) -> dict:
        launcher, launcher_sha256 = ((launcher, launcher_sha256)
            if launcher is not None and launcher_sha256 is not None else self.trusted_launcher())
        history = history or []
        context = self._context(resource, run, history, launcher_sha256=launcher_sha256)
        if handoff_checkpoint:
            if run is None:
                raise Blocked('Checkpoint handoff requires the current claimed run')
            self.guard(resource,run)
            # The probe wire format contains identities, never lifecycle claims.
            # Include the current owner solely to audit its durable checkpoint.
            context['lost_runs']=[self._lost_context_row(run)]
            context['lost_run_ids']=[run['run_id']]
        board_identity = begin_worker_observation(self.db, resource,
            workers_expected=16 if partition_workers(resource) else context["expected_workers"],
            indexes=[physical_worker(resource,i) for i in range(context["expected_workers"])])
        value = self._invoke("probe", context, launcher=launcher)
        now = self.now()
        observed_at = value.get("observed_at")
        if (value.get("contract") != CONTRACT
                or value.get("resource") != _identity(resource)
                or type(observed_at) not in (int, float) or not math.isfinite(observed_at)
                or not 0 <= now - observed_at <= PROBE_MAX_AGE):
            raise Blocked("SFT probe receipt is stale or has the wrong contract/resource identity")
        if (value.get("transport") != "direct-hugging-face"
                or value.get("gcs_access") is not False
                or value.get("normalization") != "none"):
            raise Blocked("SFT probe did not attest direct Hugging Face transport, no GCS access, and no normalization")
        dataset = value.get("dataset")
        if dataset != context["dataset"]:
            raise Blocked("SFT probe did not attest the exact pinned PostTraining9.8k parquet")
        workers = value.get("workers")
        if (not isinstance(workers, list) or len(workers) != context["expected_workers"]
                or sorted(worker.get("index") for worker in workers)
                   != list(range(context["expected_workers"]))
                or any(type(worker.get("observed_at")) not in (int, float)
                       or not 0 <= now - worker["observed_at"] <= PROBE_MAX_AGE
                       for worker in workers)):
            raise Blocked("SFT probe lacks a fresh exact all-worker barrier")
        state = value.get("state")
        if state not in {"ABSENT", "RUNNING", "SUCCEEDED", "UNKNOWN"}:
            raise Blocked("SFT probe returned an invalid workload state")
        expected_token = run and run["claim_token"]
        if expected_token is not None and value.get("claim_token") != expected_token:
            raise Blocked("SFT probe claim identity mismatch")
        if require_idle and state == "ABSENT" and any(not worker.get("device_idle") for worker in workers):
            raise Blocked("SFT process absence is not positive all-worker device idleness")
        if state == "RUNNING" and any(worker.get("claim_token") != expected_token
                                      or not worker.get("assigned_work_active")
                                      or worker.get("linger_enabled") is not True
                                      for worker in workers):
            raise Blocked(
                "Running SFT process does not own every exact scope or lingering is disabled"
            )
        publish_worker_observations(self.db, resource["resource_id"], board_identity,
            workers_expected=16 if partition_workers(resource) else context["expected_workers"],
            workers=[dict(w,index=physical_worker(resource,w["index"])) for w in workers])
        return value

    @staticmethod
    def resume_from_probe(value: dict, history: list[dict], *, handoff_run=None) -> dict:
        lost_rows = {row["run_id"]: row for row in history if row["state"] == "LOST"}
        if handoff_run is not None:
            if (value.get('state')!='RUNNING' or handoff_run.get('state') not in ACTIVE
                    or value.get('resource',{}).get('resource_id')!=handoff_run['resource_id']):
                raise Blocked('Current-owner checkpoint audit requires a positively running exact placement')
            lost_rows[handoff_run['run_id']]=handoff_run
        lost = set(lost_rows)
        if not lost:
            return {"mode": "fresh", "optimizer_step": 0}
        has_hf_resume = (
            isinstance(value.get("resume"), dict)
            and value["resume"].get("mode") == "huggingface"
        )
        if value.get("preproduction_failure_ambiguous") is True and not has_hf_resume:
            # Publication failure does not authorize discarding optimizer
            # progress. A new step-zero run requires explicit user approval.
            raise Blocked("LOST SFT pre-production evidence is ambiguous; fresh retry is prohibited without explicit step-zero authorization")
        failed = value.get("failed_before_production")
        if isinstance(failed, dict) and not has_hf_resume:
            payload = dict(failed)
            claimed = payload.pop("manifest_sha256", None)
            producer = lost_rows.get(failed.get("producer_run_id"))
            workers = value.get("workers")
            if (claimed != sha256(canonical(payload)) or producer is None
                    or failed.get("claim_token") != producer["claim_token"]
                    or failed.get("phase") not in {"STAGING", "PREFLIGHT"}
                    or failed.get("preflight_marker_present") is not False
                    or not isinstance(workers, list) or failed.get("worker_count") != len(workers)
                    or not isinstance(failed.get("worker_receipt_sha256"), list)
                    or len(failed["worker_receipt_sha256"]) != len(workers)
                    or any(not re.fullmatch(r"[0-9a-f]{64}", str(item))
                           for item in failed["worker_receipt_sha256"])):
                raise Blocked("LOST SFT failed-before-production receipt is invalid or incomplete")
            return {
                "mode": "fresh", "optimizer_step": 0, "retry_of": producer["run_id"],
                "failed_before_production": failed,
            }
        resume = value.get("resume")
        producer = lost_rows.get(resume.get("producer_run_id")) if isinstance(resume, dict) else None
        resource = value.get("resource") if isinstance(value.get("resource"), dict) else {}
        spec = SPECS.get(resource.get("experiment_id"))
        workers = value.get("workers")
        expected_process_count = spec["workers"] if spec else (
            len(workers) if isinstance(workers, list) and workers else None
        )
        expected_recovery_repo = (
            spec["final_repo"] + "-full-state-recovery" if spec else None
        )
        pointer_repo = resume.get("pointer_repo_id") if isinstance(resume, dict) else None
        pointer_path = resume.get("pointer_path") if isinstance(resume, dict) else None
        allowed_pointers = {
            (
                recovery_pointer_repo_id(
                    expected_recovery_repo, str(resume.get("producer_run_id") or "")
                ),
                "latest-recovery.json",
            ),
            (
                expected_recovery_repo,
                f"runs/{resume.get('producer_run_id')}/latest-recovery.json",
            ),
        } if isinstance(resume, dict) and expected_recovery_repo else set()
        prefix = resume.get("checkpoint_path_prefix") if isinstance(resume, dict) else None
        manifest_path = resume.get("checkpoint_manifest_path") if isinstance(resume, dict) else None
        safe_paths = (
            isinstance(prefix, str) and isinstance(manifest_path, str)
            and bool(re.fullmatch(r"[A-Za-z0-9._/-]+", prefix))
            and bool(re.fullmatch(r"[A-Za-z0-9._/-]+", manifest_path))
            and not prefix.startswith("/") and not manifest_path.startswith("/")
            and ".." not in prefix.split("/") and ".." not in manifest_path.split("/")
        )
        if (not isinstance(resume, dict) or resume.get("mode") != "huggingface"
                or producer is None
                or resume.get("producer_claim_token") != producer.get("claim_token")
                or resume.get("transport") != "direct-hugging-face"
                or resume.get("gcs_access") is not False
                or spec is None or resume.get("profile") != spec["profile"]
                or not re.fullmatch(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*",
                                    str(resume.get("repo_id", "")))
                or not re.fullmatch(r"[0-9a-f]{40}", str(resume.get("revision", "")))
                or type(resume.get("optimizer_step")) is not int
                or resume["optimizer_step"] <= 0
                or resume.get("process_count") != expected_process_count
                or not re.fullmatch(r"[0-9a-f]{64}",
                                    str(resume.get("source_manifest_sha256", "")))
                or not safe_paths
                or not re.fullmatch(r"[0-9a-f]{64}",
                                    str(resume.get("checkpoint_manifest_sha256", "")))
                or (pointer_repo, pointer_path) not in allowed_pointers
                or not re.fullmatch(r"[0-9a-f]{40}",
                                    str(resume.get("pointer_revision", "")))
                or not re.fullmatch(r"[0-9a-f]{64}",
                                    str(resume.get("pointer_manifest_sha256", "")))):
            raise Blocked("A lost SFT run requires an exact direct-Hugging-Face optimizer checkpoint receipt")
        legacy_prefix = (
            f"runs/{producer['run_id']}/checkpoints/run-{resume['optimizer_step']}/workers"
        )
        legacy_manifest = (
            f"runs/{producer['run_id']}/checkpoints/run-{resume['optimizer_step']}/manifest.json"
        )
        if resume["repo_id"] == expected_recovery_repo:
            if (prefix != legacy_prefix or manifest_path != legacy_manifest
                    or resume["revision"] != resume["pointer_revision"]):
                raise Blocked("Legacy Hugging Face recovery checkpoint path is not exact")
        elif (prefix != "workers" or manifest_path != "manifest.json"
                or resume["repo_id"] != checkpoint_repo_id(
                    expected_recovery_repo, producer["run_id"], resume["optimizer_step"]
                )):
            raise Blocked("Per-checkpoint Hugging Face recovery layout is not exact")
        if _contains_forbidden_transport(resume):
            raise Blocked("SFT recovery checkpoint uses a prohibited storage transport")
        return resume

    def handoff_for_partition(self, resource, run, target_layout_sha256):
        """Stop only this owner after an all-worker verified durable HF checkpoint.

        Retirement is completed by ordinary positive all-worker absence probes;
        the successor cannot claim until the predecessor has been fenced LOST.
        """
        import shlex
        from concurrent.futures import ThreadPoolExecutor
        from launch_posttraining98k_sft import gcloud
        self.guard(resource,run)
        if self.cloud(resource)['state']!='READY':
            raise Blocked('Current SFT placement is not freshly READY')
        observation=self.probe(resource,run=run,require_idle=False,handoff_checkpoint=True)
        resume=self.resume_from_probe(observation,[],handoff_run=run)
        if resume.get('mode')!='huggingface' or resume.get('optimizer_step',0)<=0:
            raise Blocked('SFT handoff is waiting for a verified durable full-state checkpoint')
        workers=observation['workers']
        if any(w.get('state')!='RUNNING' or not w.get('assigned_work_active') for w in workers):
            raise Blocked('Every SFT worker must prove the exact owner before handoff')
        path=self.root/run['run_id']/'partition-handoff.json'
        value=dict(run_id=run['run_id'],target_layout_sha256=target_layout_sha256,resume=resume)
        data=canonical(value)
        if path.exists():
            if path.read_bytes()!=data:
                raise Blocked('An earlier handoff intent exists; observe it before another stop')
        else:
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('xb') as f:
                f.write(data);f.flush();os.fsync(f.fileno())
        context=self._context(resource,run,[],launcher_sha256=self.trusted_launcher()[1])
        def stop(worker):
            index=worker['index']
            boot=worker.get('boot_id')
            if not isinstance(boot,str) or not re.fullmatch(r'[0-9a-f-]{36}',boot):
                raise Blocked('Worker boot evidence is missing')
            unit=f"jobman-sft-{run['run_id']}-{index}.scope"
            command=('test "$(cat /proc/sys/kernel/random/boot_id)" = '+shlex.quote(boot)
                     +' && systemctl --user stop --no-block '+shlex.quote(unit))
            gcloud(context,index,'ssh','--command='+command,timeout=45)
        with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(stop,workers))
        return dict(status='HANDOFF_STOP_REQUESTED',optimizer_step=resume['optimizer_step'])

    def recovery_history(self, history: list[dict]) -> list[dict]:
        """Exclude claims that never received a validated launch receipt.

        The claim and launch context are committed before remote staging. If
        staging is interrupted, neither proves that a workload was accepted.
        Once an exact launch receipt exists, recovery remains fail-closed and
        requires exact pre-production or Hugging Face recovery evidence.
        """
        result = []
        for row in history:
            if (row.get("state") == "LOST"
                    and not (self.root / row["run_id"] / "launch-receipt.json").is_file()):
                continue
            current = dict(row)
            try:
                detail = json.loads(str(row.get("detail", "")))
            except (TypeError, ValueError):
                detail = {}
            if isinstance(detail.get("failed_before_production"), dict):
                current["failed_before_production"] = detail["failed_before_production"]
            if isinstance(detail.get("runtime_failure"), str):
                current["runtime_failure"] = detail["runtime_failure"]
            result.append(current)
        return result

    @staticmethod
    def _lost_context_row(row: dict) -> dict:
        # Recovery is deliberately portable across compatible TPU instances.
        # Bind every historical claim to this experiment, but do not require
        # it to have run on the candidate resource selected for the retry.
        value = {key: row[key] for key in (
            "run_id", "claim_token", "experiment_id", "resource_id", "tpu_name", "zone"
        )}
        if isinstance(row.get("failed_before_production"), dict):
            value["failed_before_production"] = row["failed_before_production"]
        if isinstance(row.get("runtime_failure"), str):
            value["runtime_failure"] = row["runtime_failure"]
        return value

    def observe(self, resource: dict, run: dict) -> dict:
        cloud = self.cloud(resource)
        # PREEMPTED is a terminal positive cloud observation: the TPU runtime
        # cannot still be executing this claim even if the node record has not
        # disappeared yet. Treat it like exact absence for loss/retry fencing.
        if cloud["state"] in {"NOT_FOUND", "PREEMPTED"}:
            return {"state": "ABSENT", "observed_at": cloud["observed_at"], "cloud": cloud}
        if cloud["state"] != "READY":
            return {"state": "UNKNOWN", "observed_at": cloud["observed_at"], "cloud": cloud}
        value = self.probe(resource, run=run)
        return {**value, "cloud": cloud}

    def launch(self, resource: dict, run: dict, history: list[dict], preflight: dict) -> dict:
        self.guard(resource, run)
        launcher, launcher_digest = self.trusted_launcher()
        cloud = self.cloud(resource)
        if (cloud["state"] != "READY" or not 0 <= self.now() - cloud["observed_at"] <= PROBE_MAX_AGE):
            raise Blocked("Fresh exact Cloud TPU state is not READY")
        fresh = self.probe(resource, run=run, history=history, launcher=launcher,
                           launcher_sha256=launcher_digest)
        if fresh["state"] != "ABSENT":
            raise Blocked("Fresh post-claim all-worker probe is not idle")
        # Require the post-claim probe to select the recovery point.  A stale
        # pre-claim value is deliberately ignored except as an early gate.
        resume = self.resume_from_probe(fresh, history)
        deadline = self.now() + LAUNCH_DEADLINE_SECONDS
        context = self._context(resource, run, history, launcher_sha256=launcher_digest,
                                deadline=deadline)
        context["resume"] = resume
        directory = self.root / run["run_id"]
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = directory / "launch-context.json"
        data = canonical(context)
        try:
            with path.open("xb") as stream:
                os.chmod(path, 0o600)
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        except FileExistsError as exc:
            raise Blocked("This external claim already has a launch attempt") from exc
        self.guard(resource, run)
        receipt = self._invoke("launch", context, launcher=launcher)
        if (receipt.get("contract") != CONTRACT or receipt.get("claim_token") != run["claim_token"]
                or receipt.get("launcher_sha256") != launcher_digest
                or receipt.get("transport") != "direct-hugging-face"
                or receipt.get("gcs_access") is not False
                or receipt.get("normalization") != "none"
                or receipt.get("wandb") != WANDB
                or receipt.get("accepted") is not True):
            raise Blocked("SFT launch receipt does not bind the exact external claim and launcher")
        receipt_path = directory / "launch-receipt.json"
        receipt_data = canonical(receipt)
        try:
            with receipt_path.open("xb") as stream:
                os.chmod(receipt_path, 0o600)
                stream.write(receipt_data)
                stream.flush()
                os.fsync(stream.fileno())
        except FileExistsError as exc:
            raise Blocked("This external claim already has an accepted launch receipt") from exc
        return receipt


def _run_resource(run: dict, spec: dict) -> dict:
    if run.get("placement_json"):
        placement=json.loads(run["placement_json"])
        return dict(placement["partition"]["layout"]["resource"],experiment_id=run["experiment_id"],partition=placement["partition"])
    return {
        "resource_id": run["resource_id"],
        "tpu_name": run["tpu_name"],
        "zone": run["zone"],
        "project": "vision-mix",
        "accelerator": spec["accelerator"],
        "experiment_id": run["experiment_id"],
    }


def _completion(value: dict, spec: dict) -> tuple[str, str]:
    completion = value.get("completion")
    if (not isinstance(completion, dict) or completion.get("private") is not False
            or completion.get("repo_id") != spec["final_repo"]
            or not re.fullmatch(r"[0-9a-f]{40}", str(completion.get("revision", "")))
            or not re.fullmatch(r"[0-9a-f]{64}", str(completion.get("manifest_sha256", "")))):
        raise Blocked("SFT completion lacks an exact public Hugging Face model receipt")
    if _contains_forbidden_transport(completion):
        raise Blocked("SFT completion uses a prohibited storage transport")
    uri = f"https://huggingface.co/{completion['repo_id']}/tree/{completion['revision']}"
    return uri, sha256(canonical(completion))


def tick(database, *, launch: bool = False, adapter: Adapter | None = None) -> list[dict]:
    """Observe active claims, then claim at most one compatible TPU per SFT."""
    adapter = adapter or Adapter(database)
    store = ExternalRuns(database)
    assigned = inventory(database)
    diagnostics = []

    # A prior controller version briefly used a non-canonical shard name for
    # an SFT restart.  Keep observing any such fenced claim until positive
    # worker/cloud evidence retires it; otherwise its global resource lease
    # would block the canonical successor forever.  This path never launches
    # an orphan or treats it as progress for the registered canonical shard.
    for experiment_id, spec in SPECS.items():
        orphaned = [
            row for row in store.rows(experiment_id)
            if row["state"] in ACTIVE and row["shard_id"] != shard_for(experiment_id)
        ]
        for run in orphaned:
            row = {
                "experiment_id": experiment_id,
                "resource_id": run["resource_id"],
                "tpu_name": run["tpu_name"],
                "run_id": run["run_id"],
                "adapter": "posttraining98k-sft",
            }
            try:
                observation = adapter.observe(_run_resource(run, spec), run)
                state = observation["state"]
                final = {}
                if state == "SUCCEEDED":
                    uri, checksum = _completion(observation, spec)
                    final = {"output_uri": uri, "output_checksum": checksum}
                current = store.observe(
                    run["claim_token"], state,
                    detail="Non-canonical SFT claim observed for safe retirement.",
                    now=observation["observed_at"], **final,
                )
                row.update(status=current["state"], observed_at=observation["observed_at"])
            except Exception as exc:
                store.observe(
                    run["claim_token"], "UNKNOWN",
                    detail="Non-canonical SFT observation uncertain: " + str(exc)[-1200:],
                )
                row.update(status="UNKNOWN", observed_at=adapter.now(), reason=str(exc)[-1200:])
            diagnostics.append(row)

    for experiment_id, spec in SPECS.items():
        shard = shard_for(experiment_id)
        database.register_experiment_shards(experiment_id, [shard])
        history = [row for row in store.rows(experiment_id) if row["shard_id"] == shard]
        active = [row for row in history if row["state"] in ACTIVE]
        for run in active:
            row = {"experiment_id": experiment_id, "resource_id": run["resource_id"],
                   "tpu_name": run["tpu_name"], "run_id": run["run_id"],
                   "adapter": "posttraining98k-sft"}
            try:
                observation = adapter.observe(_run_resource(run, spec), run)
                state = observation["state"]
                final = {}
                if state == "SUCCEEDED":
                    uri, checksum = _completion(observation, spec)
                    final = {"output_uri": uri, "output_checksum": checksum}
                try:
                    prior_detail = json.loads(run.get("detail") or "{}")
                except (ValueError, TypeError):
                    prior_detail = {}
                launch_failure = prior_detail.get("launch_failure") if isinstance(prior_detail, dict) else None
                detail = canonical({
                    "launch_failure": launch_failure,
                    "run_id": run["run_id"], "run_kind": "sft-training",
                    "phase": "training" if state == "RUNNING" else state.lower(),
                    "observation_time": observation["observed_at"],
                    "workers": capture_worker_inspection(observation.get("workers")),
                    "progress": observation.get("progress"),
                    "progress_observed_at": observation["observed_at"] if observation.get("progress") else None,
                    "assigned_work_active": state == "RUNNING",
                    "transport": "direct-hugging-face",
                    "gcs_access": False,
                    "normalization": "none",
                    "runtime_phase": observation.get("runtime_phase"),
                    "publication_failure": observation.get("publication_failure"),
                    "publication_stage": observation.get("publication_stage"),
                    "runtime_failure": observation.get("runtime_failure"),
                    "failed_before_production": observation.get("failed_before_production"),
                    "preproduction_failure_ambiguous": observation.get("preproduction_failure_ambiguous", False),
                }).decode()
                current = store.observe(run["claim_token"], state, detail=detail,
                                        now=observation["observed_at"], **final)
                progress = observation.get('progress')
                if state == 'RUNNING' and isinstance(progress,dict) and type(progress.get('completed')) is int:
                    database.record_workload_heartbeat(experiment_id, job_id=None, phase='training',
                        completed_units=progress['completed'], total_units=progress.get('total'),
                        observed_at=observation['observed_at'],
                        detail='Verified all-worker optimizer lower bound from local full-state checkpoints; not upload progress.')
                row.update(status=current["state"], observed_at=observation["observed_at"])
                if state != "RUNNING" and launch_failure:
                    row["reason"] = launch_failure
            except Exception as exc:
                current = next(item for item in store.rows(experiment_id)
                               if item["claim_token"] == run["claim_token"])
                if current["state"] in ACTIVE:
                    try:
                        previous = json.loads(current.get("detail") or "{}")
                    except (ValueError, TypeError):
                        previous = {}
                    store.observe(run["claim_token"], "UNKNOWN", detail=canonical({
                        "run_id": run["run_id"], "run_kind": "sft-training",
                        "phase": "unknown", "assigned_work_active": False,
                        "launch_failure": previous.get("launch_failure") if isinstance(previous, dict) else None,
                        "observation_failure": str(exc)[-1200:],
                    }).decode())
                row.update(status="UNKNOWN", observed_at=adapter.now(), reason=str(exc)[-1200:])
            diagnostics.append(row)

        # A claim that became LOST is only reconsidered on the next cycle.
        if active:
            continue
        history = [row for row in store.rows(experiment_id) if row["shard_id"] == shard]
        if history and history[-1]["state"] == "SUCCEEDED":
            continue
        recovery_history = (
            adapter.recovery_history(history)
            if hasattr(adapter, "recovery_history") else history
        )
        owners = {row["resource_id"] for row in store.rows() if row["state"] in ACTIVE}
        candidates = [row for row in assigned.values() if row["experiment_id"] == experiment_id]
        # User explicitly authorized a separate step-zero run on this TPU.
        # Retain the old shard's history; do not reinterpret lost checkpoints.
        if experiment_id == OLMO_EXPERIMENT and not history:
            candidates = [row for row in candidates if row["resource_id"] == OLMO_FRESH_RESOURCE or row.get("partition")]
        preproduction_failures = Counter(
            row["resource_id"]
            for row in recovery_history
            if row.get("state") == "LOST"
            and isinstance(row.get("failed_before_production"), dict)
            # This signature was caused by the old controller writing a
            # collective preflight marker on only one host-local filesystem;
            # it is not evidence that the TPU resource itself is unhealthy.
            and row["failed_before_production"].get("failure_kind")
                != "multihost-local-preflight-marker-skew"
        )
        # Prefer a different compatible TPU after a node-local pre-production
        # failure.  The failed resource remains assigned and recoverable, but
        # is considered only after candidates with fewer failed preflights.
        for resource in sorted(
            candidates,
            key=lambda item: (preproduction_failures[item["resource_id"]], item["resource_id"]),
        ):
            row = {"experiment_id": experiment_id, "resource_id": resource["resource_id"],
                   "tpu_name": resource["tpu_name"], "adapter": "posttraining98k-sft"}
            name, reason = capability(resource)
            if not name:
                status = "BLOCKED_V5P_PREFLIGHT" if resource.get("accelerator") == "v5p-8" else "BLOCKED_TOPOLOGY"
                diagnostics.append({**row, "status": status, "reason": reason,
                                    "observed_at": adapter.now()})
                continue
            if resource["resource_id"] in owners and not resource.get("partition"):
                diagnostics.append({**row, "status": "BUSY_EXTERNAL_CLAIM",
                                    "reason": "Another external run owns this resource.",
                                    "observed_at": adapter.now()})
                continue
            failure_count = preproduction_failures[resource["resource_id"]]
            if failure_count >= MAX_PREPRODUCTION_FAILURES_PER_RESOURCE:
                diagnostics.append({
                    **row,
                    "status": "BLOCKED_REPEATED_PREFLIGHT",
                    "reason": (
                        f"Resource quarantined after {failure_count} validated "
                        "pre-production failures; another assigned TPU is required."
                    ),
                    "observed_at": adapter.now(),
                })
                continue
            try:
                adapter.guard(resource)
                cloud = adapter.cloud(resource)
                if cloud["state"] != "READY":
                    raise Blocked("Fresh exact Cloud TPU state is not READY")
                _, _ = adapter.trusted_launcher()
                preflight = adapter.probe(resource, history=recovery_history)
                if preflight["state"] != "ABSENT":
                    raise Blocked("Fresh exact all-worker probe is not idle")
                adapter.resume_from_probe(preflight, recovery_history)
                validate_launch_capacity(preflight)
                if not launch:
                    diagnostics.append({**row, "status": "ELIGIBLE",
                                        "reason": "Fresh READY, capacity hold, launcher, and all-worker idleness verified; launch disabled.",
                                        "observed_at": preflight["observed_at"]})
                    break
                # Repeat ownership immediately before the transactional shard claim.
                if any(item["state"] in ACTIVE and item["resource_id"] == resource["resource_id"]
                       for item in store.rows()):
                    raise Blocked("Another external run claimed this resource during preflight")
                run = store.claim(experiment_id, shard, resource["resource_id"],
                                  expected_tpu_name=resource["tpu_name"],placement=claim_placement(resource))
                try:
                    adapter.launch(resource, run, recovery_history, preflight)
                    diagnostics.append({**row, "status": "LAUNCHING", "run_id": run["run_id"],
                                        "observed_at": adapter.now()})
                except Exception as exc:
                    store.observe(run["claim_token"], "UNKNOWN", detail=canonical({
                        "run_id": run["run_id"], "run_kind": "sft-training",
                        "phase": "launch-uncertain", "assigned_work_active": False,
                        "launch_failure": str(exc)[-1200:],
                    }).decode())
                    diagnostics.append({**row, "status": "UNKNOWN", "run_id": run["run_id"],
                                        "reason": str(exc)[-1200:], "observed_at": adapter.now()})
                break
            except Exception as exc:
                diagnostics.append({**row, "status": "BLOCKED",
                                    "reason": str(exc)[-1200:], "observed_at": adapter.now()})
    return diagnostics
