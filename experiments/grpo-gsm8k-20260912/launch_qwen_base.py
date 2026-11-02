"""Claim and launch only the staged Qwen base-start run on v5p slice 0."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import time

import yaml

from jobman.board import BoardRegistry, build_snapshot, default_registry_path, load_registry
from jobman.board_assignments import request_lock
from jobman.board_capacity import capacity_script_sha256
from jobman.board_probe import probe_resource
from jobman.database import Database
from jobman.external import ExternalRuns

from launch_qwen_pair import ACTIVE, ROOT, RUNS, atomic_text, launch_worker, ssh, validate_inputs


RUN = RUNS[0]


def claim(database, verification):
    store = ExternalRuns(database)
    registry_path = default_registry_path(database)
    registry_payload = yaml.safe_load(registry_path.read_text()) or {"version": 1, "experiments": []}
    snapshot = build_snapshot(database, load_registry(registry_path))
    resource = next(row for row in snapshot["resources"] if row["resource_id"] == RUN["resource"])
    identity = database.resource_observation_identity(RUN["resource"])
    if (not identity or identity.get("tpu_name") != RUN["tpu"]
            or identity.get("zone") != "us-east5-a" or identity.get("accelerator") != "v5p-128"):
        raise RuntimeError("Exact TPU identity changed before claim")
    if not capacity_script_sha256(database, resource):
        raise RuntimeError("Native owner is no longer a verified capacity holder")
    if verification.get("error") or verification.get("workers_observed") != 16:
        raise RuntimeError("Fresh all-worker idle verification failed")
    owners = store.rows()
    if any(owner["state"] in ACTIVE and (
            owner["resource_id"] == RUN["resource"] or owner["experiment_id"] == RUN["experiment"])
            for owner in owners):
        raise RuntimeError("Resource or experiment gained an active external owner")

    for experiment in registry_payload.get("experiments", []):
        experiment["assigned_resource_ids"] = [
            rid for rid in experiment.get("assigned_resource_ids", []) if rid != RUN["resource"]
        ]
    definition = {
        "id": RUN["experiment"],
        "title": "Qwen3.5 35B-A3B GSM8K GRPO · base start",
        "task_kind": "training",
        "portable_task": RUN["portable_task"],
        "compatible_accelerators": ["v5p-128"],
        "allowed_regions": ["us-east5"],
        "artifact_buckets": {"us-east5": ["rebecca_east5"]},
        "assigned_resource_ids": [RUN["resource"]],
        "priority": "high",
    }
    existing = next((item for item in registry_payload.get("experiments", [])
                     if item["id"] == RUN["experiment"]), None)
    if existing is not None and existing != definition:
        raise RuntimeError("Existing experiment registry entry differs from launch contract")
    if existing is None:
        registry_payload.setdefault("experiments", []).append(definition)
    BoardRegistry.model_validate(registry_payload)

    mapping_path = database.root / "board-resource-assignments.json"
    mapping = json.loads(mapping_path.read_text()) if mapping_path.is_file() else {}
    mapping[RUN["resource"]] = {
        "experiment_id": RUN["experiment"], "identity": identity,
        "observed_at": verification["observed_at"],
        "request_id": "user-grpo-qwen-base-20260912-r1",
        "reason": "User-authorized GRPO launch after fresh locked all-worker idle proof",
    }
    database.register_experiment_shards(RUN["experiment"], ["gsm8k-grpo"])
    atomic_text(ROOT / "control-board-before-qwen-base-grpo.yaml", registry_path.read_text())
    atomic_text(registry_path, yaml.safe_dump(registry_payload, sort_keys=False))
    atomic_text(mapping_path, json.dumps(mapping, sort_keys=True, separators=(",", ":")) + "\n")
    return store.claim(RUN["experiment"], "gsm8k-grpo", RUN["resource"], expected_tpu_name=RUN["tpu"])


def start_and_verify(saved) -> None:
    store = ExternalRuns(Database())
    try:
        with ThreadPoolExecutor(max_workers=16) as executor:
            futures = [executor.submit(launch_worker, RUN, worker) for worker in range(16)]
            for future in as_completed(futures):
                future.result()
        time.sleep(5)
        with ThreadPoolExecutor(max_workers=16) as executor:
            futures = []
            for worker in range(16):
                pid = ROOT / f"{RUN['job_id']}.worker-{worker}.pid"
                futures.append(executor.submit(
                    ssh, RUN["tpu"], worker, f"test -s {pid} && kill -0 $(cat {pid})", timeout=120))
            for future in as_completed(futures):
                future.result()
    except Exception as exc:
        store.observe(saved["claim_token"], "UNKNOWN",
                      detail="Partial multihost setup launch requires reconciliation: " + str(exc)[-700:])
        raise
    store.observe(saved["claim_token"], "RUNNING",
                  detail="16 guarded non-Pathways MaxText-Tunix setup launchers accepted; optimizer progress not yet verified")


def main() -> None:
    manifest_path = ROOT / "qwen-base-launch.json"
    if manifest_path.exists():
        raise RuntimeError("Launch manifest already exists; inspect rather than duplicate")
    hashes = validate_inputs()
    staged = json.loads((ROOT / "qwen-pair-staged.json").read_text())
    if staged.get("payload_sha256") != hashes or staged.get("workers_verified") != 32:
        raise RuntimeError("Staging receipt does not match current payload")
    database = Database()
    with (database.root / "external-inference-controller.lock").open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        snapshot = build_snapshot(database, load_registry(default_registry_path(database)))
        resource = next(row for row in snapshot["resources"] if row["resource_id"] == RUN["resource"])
        verification = probe_resource(database, resource)
        with request_lock(database.root):
            saved = claim(database, verification)
        start_and_verify(saved)
    manifest = {
        "created_at": time.time(), "revision": "cc79eb8b0172849875f9dd767946113dc9c40d28",
        "verification": verification, "experiment": RUN["experiment"],
        "resource": RUN["resource"], "tpu": RUN["tpu"], "run_id": saved["run_id"],
        "claim_token": saved["claim_token"],
    }
    atomic_text(manifest_path, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
