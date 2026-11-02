"""Launch the user-authorized Gemma 4 SFT-start GRPO trial on v5p-16."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import time

import yaml

from jobman.board import BoardRegistry, build_snapshot, default_registry_path, load_registry
from jobman.board_assignments import read_requests, request_lock, write_requests
import jobman.board_probe as board_probe
from jobman.cloud import CloudRuntime
from jobman.config import load_queue
from jobman.database import Database
from jobman.external import ExternalRuns

from launch_qwen_pair import ROOT, atomic_text, sha256, ssh, stage_worker


EXPERIMENT = "gemma4-26b-a4b-gsm8k-grpo-sft-start-20260912-r1"
RESOURCE = "olmo31-aime24-v5p16-x4-20260905-r1:3"
QUEUE = "olmo31-aime24-v5p16-x4-20260905-r1"
TPU = "rebecca-us-east5-a-v5p16-machine-1"
CONFIG = "rl_gsm8k_gemma4_26b_a4b_sft_start_v5p16.yml"
JOB_ID = "gemma4-grpo-sft-start-v5p16-r1"
SMOKE = JOB_ID + "-smoke"
SMOKE_OUTPUT = "gs://rebecca_east5/afterpretraining/grpo-gsm8k/smoke/gemma4-sft-v5p16-r1"
CHECKPOINT_METADATA = (
    "gs://rebecca_east5/afterpretraining/"
    "gemma4-26b-a4b-gsm8k-sft-step233-hfbridge-186f7e33/0/_CHECKPOINT_METADATA"
)
QUEUE_CONFIG = Path(
    "/home/rebecca/.local/state/jobman/queues/olmo31-aime24-v5p16-x4-20260905-r1/"
    "snapshots/1883a8445cfa469fe3b2bdae93be6975e53bc9263b14d8c05cf57aee1d9cbb10/queue.yaml"
)
ACTIVE = {"LAUNCHING", "RUNNING", "UNKNOWN"}

RUN = {
    "experiment": EXPERIMENT,
    "resource": RESOURCE,
    "tpu": TPU,
    "config": CONFIG,
    "job_id": JOB_ID,
    "smoke": SMOKE,
    "smoke_output": SMOKE_OUTPUT,
}


def command(args, *, capture=False, timeout=600):
    return subprocess.run(
        args, check=True, text=True, capture_output=capture, timeout=timeout
    )


def validate_inputs() -> dict[str, str]:
    files = {
        "source": ROOT / "maxtext-cc79eb8b0172849875f9dd767946113dc9c40d28.tar.gz",
        "assets": ROOT / "qwen-assets.tar.gz",
        "entry": ROOT / "external_entry.sh",
        "run": ROOT / "run_nonpathways.sh",
        "tpu_inference": ROOT / "tpu_inference-0.0.0.post2.tar.gz",
        "token": Path("/home/rebecca/.cache/huggingface/token"),
    }
    if any(not path.is_file() or not path.stat().st_size for path in files.values()):
        raise RuntimeError("Pinned launch payload is incomplete")
    region = command(
        ["gcloud", "storage", "buckets", "describe", "gs://rebecca_east5",
         "--format=value(location)"], capture=True, timeout=120
    ).stdout.strip()
    if region != "US-EAST5":
        raise RuntimeError("Gemma checkpoint/output bucket is not region-local")
    metadata = json.loads(command(
        ["gcloud", "storage", "cat", CHECKPOINT_METADATA], capture=True, timeout=120
    ).stdout)
    if not metadata.get("item_handlers"):
        raise RuntimeError("Gemma SFT checkpoint is not committed")
    return {key: sha256(path) for key, path in files.items()}


def stage_gemma_assets(worker: int) -> None:
    source_dir = Path("/home/rebecca/gemma4-26b-gsm8k-20260911/model-assets")
    names = (
        "config.json", "generation_config.json", "model.safetensors.index.json",
        "processor_config.json", "tokenizer.json", "tokenizer_config.json",
    )
    sources = [source_dir / name for name in names]
    if any(not path.is_file() or not path.stat().st_size for path in sources):
        raise RuntimeError("Local Gemma tokenizer/config assets are incomplete")
    destination = "/home/rebecca/gemma4-26b-gsm8k-20260911/model-assets"
    ssh(TPU, worker, "mkdir -p " + destination)
    command([
        "gcloud", "compute", "tpus", "tpu-vm", "scp",
        *[str(path) for path in sources], f"{TPU}:{destination}/",
        "--project=vision-mix", "--zone=us-east5-a",
        f"--worker={worker}", "--quiet",
    ], timeout=600)


def prepare_and_stage(hashes: dict[str, str]) -> None:
    cloud = CloudRuntime(load_queue(QUEUE_CONFIG))
    cloud.validate_bucket_region()
    cloud.prepare(TPU, ROOT / "gemma-sft-v5p16-prepare")
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(stage_worker, RUN, worker, hashes) for worker in range(2)]
        for future in as_completed(futures):
            future.result()
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(stage_gemma_assets, worker) for worker in range(2)]
        for future in as_completed(futures):
            future.result()
    checks = (
        "set -euo pipefail; "
        "test \"$(findmnt -n -o SOURCE /home/rebecca/bucket)\" = rebecca_east5; "
        "test -s /home/rebecca/gemma4-26b-gsm8k-20260911/model-assets/tokenizer.json; "
        "test -s /home/rebecca/gemma4-26b-gsm8k-20260911/model-assets/tokenizer_config.json"
    )
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(ssh, TPU, worker, "bash -lc " + shlex.quote(checks))
            for worker in range(2)
        ]
        for future in as_completed(futures):
            future.result()
    atomic_text(ROOT / "gemma-sft-v5p16-staged.json", json.dumps({
        "completed_at": time.time(), "payload_sha256": hashes,
        "workers_verified": 2,
    }, indent=2, sort_keys=True) + "\n")


def verify_idle(database: Database) -> dict:
    board_probe.CLOUD_TIMEOUT_SECONDS = 90
    snapshot = build_snapshot(database, load_registry(default_registry_path(database)))
    resource = next(
        (row for row in snapshot["resources"] if row["resource_id"] == RESOURCE), None
    )
    if resource is None:
        raise RuntimeError("Exact v5p-16 resource is missing from the control board")
    result = board_probe.probe_resource(database, resource)
    observations = json.loads(
        (database.root / "board-worker-observations.json").read_text()
    )
    receipt = next(
        (row for row in observations.get("resources", [])
         if row.get("resource_id") == RESOURCE), None
    )
    workers = receipt.get("workers", []) if receipt else []
    if (result.get("error") or result.get("workers_observed") != 2
            or len(workers) != 2
            or any(worker.get("error") or worker.get("device_idle") is not True
                   or worker.get("device_pids") or worker.get("processes")
                   for worker in workers)):
        raise RuntimeError("Fresh v5p-16 idle proof failed: " + json.dumps(result))
    return result


def launch_worker(worker: int, run_id: str | None = None, *, attempt: int = 1,
                  production_run_name: str = "", production_output: str = "") -> None:
    run_id = run_id or JOB_ID
    log = ROOT / f"{JOB_ID}.worker-{worker}.log"
    status = ROOT / f"{JOB_ID}.worker-{worker}.status.json"
    pid = ROOT / f"{JOB_ID}.worker-{worker}.pid"
    launch = (
        "nohup env "
        f"TPU_NAME={TPU} TPU_ZONE=us-east5-a TPU_WORKER_COUNT=2 "
        f"JOBMAN_QUEUE_NAME={QUEUE} JOB_ID={JOB_ID} ATTEMPT={attempt} "
        f"BUCKET_MOUNT=/home/rebecca/bucket {ROOT}/tracked_entry.py "
        f"--log {log} --status {status} --run-id {shlex.quote(run_id)} "
        f"--job-id {JOB_ID} --worker {worker} --total-steps 233 "
        f"--wandb-project gsm8k-grpo-maxtext-tunix "
        f"--wandb-run-name {shlex.quote(production_run_name or JOB_ID)} -- "
        f"{ROOT}/external_entry.sh {TPU} {CONFIG} {SMOKE} {SMOKE_OUTPUT} 2 {QUEUE} 4 "
        f"{shlex.quote(production_run_name)} {shlex.quote(production_output)} "
        f">/dev/null 2>&1 </dev/null & echo $! >{pid}"
    )
    ssh(TPU, worker, "bash -lc " + shlex.quote(launch))


def main() -> None:
    receipt_path = ROOT / "gemma-sft-v5p16-launch.json"
    if receipt_path.exists():
        raise RuntimeError("Launch receipt exists; inspect rather than duplicate")
    hashes = validate_inputs()
    staged_path = ROOT / "gemma-sft-v5p16-staged.json"
    if (not staged_path.exists()
            or json.loads(staged_path.read_text()).get("payload_sha256") != hashes):
        prepare_and_stage(hashes)

    database = Database()
    verification = verify_idle(database)
    store = ExternalRuns(database)
    with (database.root / "external-inference-controller.lock").open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with request_lock(database.root):
            identity = database.resource_observation_identity(RESOURCE)
            if (not identity or identity.get("tpu_name") != TPU
                    or identity.get("zone") != "us-east5-a"
                    or identity.get("accelerator") != "v5p-16"):
                raise RuntimeError("Exact v5p-16 identity changed before claim")
            if any(row["resource_id"] == RESOURCE and row["state"] in ACTIVE
                   for row in store.rows()):
                raise RuntimeError("v5p-16 acquired an active external owner")
            if any(row["experiment_id"] == EXPERIMENT and row["state"] in ACTIVE
                   for row in store.rows()):
                raise RuntimeError("Gemma SFT GRPO already has an active placement")

            registry_path = default_registry_path(database)
            registry_data = yaml.safe_load(registry_path.read_text())
            for experiment in registry_data.get("experiments", []):
                experiment["assigned_resource_ids"] = [
                    rid for rid in experiment.get("assigned_resource_ids", [])
                    if rid != RESOURCE
                ]
                if experiment.get("id") == EXPERIMENT:
                    compatible = experiment.setdefault("compatible_accelerators", [])
                    if "v5p-16" not in compatible:
                        compatible.append("v5p-16")
                    experiment["assigned_resource_ids"] = [RESOURCE]
            BoardRegistry.model_validate(registry_data)

            mapping_path = database.root / "board-resource-assignments.json"
            mapping = json.loads(mapping_path.read_text()) if mapping_path.is_file() else {}
            mapping[RESOURCE] = {
                "experiment_id": EXPERIMENT,
                "identity": identity,
                "observed_at": verification["observed_at"],
                "request_id": "user-gemma-sft-v5p16-20260913",
                "reason": "User-authorized v5p-16 GRPO trial after fresh two-worker idle proof",
            }
            requests = read_requests(database.root)
            for request in requests["requests"]:
                if request.get("status") != "PENDING":
                    continue
                request["assignments"] = [
                    row for row in request.get("assignments", [])
                    if row.get("experiment_id") != EXPERIMENT
                ]
                if not request["assignments"]:
                    request.update(
                        status="CANCELLED", processed_at=time.time(),
                        reason="Superseded by active user-authorized v5p-16 placement",
                    )

            database.register_experiment_shards(EXPERIMENT, ["gsm8k-grpo"])
            atomic_text(registry_path, yaml.safe_dump(registry_data, sort_keys=False))
            atomic_text(mapping_path, json.dumps(
                mapping, sort_keys=True, separators=(",", ":")
            ) + "\n")
            write_requests(database.root, requests)
            saved = store.claim(
                EXPERIMENT, "gsm8k-grpo", RESOURCE, expected_tpu_name=TPU
            )

        try:
            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = [
                    executor.submit(launch_worker, worker, saved["run_id"])
                    for worker in range(2)
                ]
                for future in as_completed(futures):
                    future.result()
            time.sleep(5)
            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = [
                    executor.submit(
                        ssh, TPU, worker,
                        f"test -s {ROOT}/{JOB_ID}.worker-{worker}.pid && "
                        f"kill -0 $(cat {ROOT}/{JOB_ID}.worker-{worker}.pid)",
                        timeout=120,
                    ) for worker in range(2)
                ]
                for future in as_completed(futures):
                    future.result()
        except Exception as exc:
            store.observe(
                saved["claim_token"], "UNKNOWN",
                detail="Partial v5p-16 launch requires reconciliation: " + str(exc)[-700:],
            )
            raise
        store.observe(
            saved["claim_token"], "RUNNING",
            detail=("Two non-Pathways MaxText-Tunix v5p-16 launchers accepted; "
                    "optimizer progress not yet verified"),
        )

    atomic_text(receipt_path, json.dumps({
        "created_at": time.time(), "experiment": EXPERIMENT,
        "resource": RESOURCE, "tpu": TPU, "run_id": saved["run_id"],
        "claim_token": saved["claim_token"], "payload_sha256": hashes,
    }, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"experiment": EXPERIMENT, "resource": RESOURCE,
                      "tpu": TPU, "run_id": saved["run_id"]}, sort_keys=True))


if __name__ == "__main__":
    main()
