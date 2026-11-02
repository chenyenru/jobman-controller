"""User-authorized transfer of the idle v5p-128 hold to Qwen base GRPO."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
from pathlib import Path
import time

import yaml

import jobman.board_probe as board_probe
from jobman.board import build_snapshot, default_registry_path, load_registry
from jobman.board_assignments import request_lock
from jobman.database import Database
from jobman.external import ExternalRuns

from launch_qwen_pair import ACTIVE, QUEUE, ROOT, RUNS, atomic_text, launch_worker, ssh, stage_worker, validate_inputs


RUN = dict(
    RUNS[0],
    resource=QUEUE + ":1",
    tpu="rebecca-jobman-suspended-refresh-east5a-v5p128-x2-20260905-r1-2",
    job_id="qwen35-grpo-base-start-v5p128-slice1-takeover-r1",
    smoke="qwen35-grpo-base-start-v5p128-slice1-takeover-r1-smoke",
    smoke_output="gs://rebecca_east5/afterpretraining/grpo-gsm8k/smoke/qwen35-base-v5p128-slice1-takeover-r1",
)


def verify_idle(database: Database) -> dict:
    registry = load_registry(default_registry_path(database))
    snapshot = build_snapshot(database, registry)
    resource = next(
        (row for row in snapshot["resources"] if row["resource_id"] == RUN["resource"]),
        None,
    )
    if resource is None:
        raise RuntimeError("Exact takeover resource is absent from the control board")
    board_probe.CLOUD_TIMEOUT_SECONDS = 60
    result = board_probe.probe_resource(database, resource)
    observations = json.loads(
        (database.root / "board-worker-observations.json").read_text()
    )
    receipt = next(
        (row for row in observations.get("resources", [])
         if row.get("resource_id") == RUN["resource"]),
        None,
    )
    workers = receipt.get("workers", []) if receipt else []
    if (result.get("error") or result.get("workers_observed") != 16
            or len(workers) != 16
            or any(worker.get("error") or worker.get("device_idle") is not True
                   or worker.get("device_pids") or worker.get("processes")
                   for worker in workers)):
        raise RuntimeError(
            "Fresh all-worker/device idle proof failed: "
            + json.dumps(result, sort_keys=True)
        )
    return result


def main() -> None:
    receipt = ROOT / "qwen-base-slice1-takeover-launch.json"
    if receipt.exists():
        raise RuntimeError("Launch receipt already exists; inspect instead of duplicating")
    hashes = validate_inputs()
    staged_path = ROOT / "qwen-base-slice1-takeover-staged.json"
    if staged_path.exists():
        staged = json.loads(staged_path.read_text())
        if staged.get("payload_sha256") != hashes or staged.get("workers_verified") != 16:
            raise RuntimeError("Takeover staging receipt does not match the pinned payload")
    else:
        with ThreadPoolExecutor(max_workers=16) as executor:
            for future in as_completed([
                executor.submit(stage_worker, RUN, worker, hashes) for worker in range(16)
            ]):
                future.result()
        atomic_text(staged_path, json.dumps({
            "completed_at": time.time(),
            "payload_sha256": hashes,
            "workers_verified": 16,
        }, sort_keys=True, indent=2) + "\n")

    database = Database()
    store = ExternalRuns(database)
    verification = verify_idle(database)
    with (database.root / "external-inference-controller.lock").open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        displaced = []
        with request_lock(database.root):
            identity = database.resource_observation_identity(RUN["resource"])
            if (not identity or identity.get("tpu_name") != RUN["tpu"]
                    or identity.get("zone") != "us-east5-a"
                    or identity.get("accelerator") != "v5p-128"):
                raise RuntimeError("Exact TPU identity changed before transfer")
            for owner in store.rows():
                if owner["resource_id"] == RUN["resource"] and owner["state"] in ACTIVE:
                    store.observe(
                        owner["claim_token"], "ABSENT",
                        detail="First positive absence observation for user-authorized idle-hold transfer",
                    )
                    displaced.append(owner["claim_token"])

        if displaced:
            time.sleep(31)
            verification = verify_idle(database)

        with request_lock(database.root):
            identity = database.resource_observation_identity(RUN["resource"])
            if (not identity or identity.get("tpu_name") != RUN["tpu"]
                    or identity.get("zone") != "us-east5-a"
                    or identity.get("accelerator") != "v5p-128"):
                raise RuntimeError("Exact TPU identity changed during transfer fence")
            for token in displaced:
                owner = next(row for row in store.rows() if row["claim_token"] == token)
                if owner["state"] in ACTIVE:
                    store.observe(
                        token, "ABSENT",
                        detail="Second positive absence observation; idle capacity hold transferred by user authorization",
                    )
            if any(owner["resource_id"] == RUN["resource"] and owner["state"] in ACTIVE
                   for owner in store.rows()):
                raise RuntimeError("Prior external hold remained active after the transfer fence")
            if any(owner["experiment_id"] == RUN["experiment"] and owner["state"] in ACTIVE
                   for owner in store.rows()):
                raise RuntimeError("Qwen base already has an active placement")

            registry_path = default_registry_path(database)
            registry = yaml.safe_load(registry_path.read_text())
            for experiment in registry.get("experiments", []):
                experiment["assigned_resource_ids"] = [
                    rid for rid in experiment.get("assigned_resource_ids", [])
                    if rid != RUN["resource"]
                ]
                if experiment.get("id") == RUN["experiment"]:
                    experiment["assigned_resource_ids"] = [RUN["resource"]]
            mapping_path = database.root / "board-resource-assignments.json"
            mapping = json.loads(mapping_path.read_text()) if mapping_path.is_file() else {}
            mapping[RUN["resource"]] = {
                "experiment_id": RUN["experiment"],
                "identity": identity,
                "observed_at": verification["observed_at"],
                "request_id": "user-qwen-base-slice1-takeover-20260913",
                "reason": "User-authorized transfer of idle capacity hold",
            }
            database.register_experiment_shards(RUN["experiment"], ["gsm8k-grpo"])
            atomic_text(registry_path, yaml.safe_dump(registry, sort_keys=False))
            atomic_text(mapping_path, json.dumps(mapping, sort_keys=True, separators=(",", ":")) + "\n")
            saved = store.claim(
                RUN["experiment"], "gsm8k-grpo", RUN["resource"],
                expected_tpu_name=RUN["tpu"],
            )

        try:
            with ThreadPoolExecutor(max_workers=16) as executor:
                for future in as_completed([
                    executor.submit(launch_worker, RUN, worker) for worker in range(16)
                ]):
                    future.result()
            time.sleep(5)
            with ThreadPoolExecutor(max_workers=16) as executor:
                checks = []
                for worker in range(16):
                    pid = ROOT / f"{RUN['job_id']}.worker-{worker}.pid"
                    checks.append(executor.submit(
                        ssh, RUN["tpu"], worker,
                        f"test -s {pid} && kill -0 $(cat {pid})", timeout=120,
                    ))
                for future in as_completed(checks):
                    future.result()
        except Exception as exc:
            store.observe(saved["claim_token"], "UNKNOWN", detail="Partial launch requires reconciliation: " + str(exc)[-700:])
            raise
        store.observe(
            saved["claim_token"], "RUNNING",
            detail="16 non-Pathways MaxText-Tunix GRPO launchers accepted; optimizer progress not yet verified",
        )

    atomic_text(receipt, json.dumps({
        "created_at": time.time(), "experiment": RUN["experiment"],
        "resource": RUN["resource"], "tpu": RUN["tpu"],
        "run_id": saved["run_id"], "claim_token": saved["claim_token"],
        "payload_sha256": hashes,
    }, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"experiment": RUN["experiment"], "resource": RUN["resource"],
                      "tpu": RUN["tpu"], "run_id": saved["run_id"]}, sort_keys=True))


if __name__ == "__main__":
    main()
