"""Stage, claim, and launch the two authorized Qwen GRPO runs on exact v5p holds."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

import yaml

from jobman.board import BoardRegistry, build_snapshot, default_registry_path, load_registry
from jobman.board_assignments import request_lock
from jobman.board_capacity import capacity_script_sha256
from jobman.board_probe import probe_resource
from jobman.database import Database
from jobman.external import ExternalRuns


ROOT = Path("/home/rebecca/grpo-gsm8k-20260912")
PROJECT = "vision-mix"
ZONE = "us-east5-a"
QUEUE = "suspended-refresh-east5a-v5p128-x2-20260905-r1"
REVISION = "cc79eb8b0172849875f9dd767946113dc9c40d28"
ACTIVE = {"LAUNCHING", "RUNNING", "UNKNOWN"}
RUNS = (
    {
        "experiment": "qwen35-a3b-gsm8k-grpo-base-start-20260912-r1",
        "resource": QUEUE + ":0",
        "tpu": "rebecca-jobman-suspended-refresh-east5a-v5p128-x2-20260905-r1-1",
        "config": "rl_gsm8k_qwen3_5_35b_a3b_base_start.yml",
        "job_id": "qwen35-grpo-base-start-selected-v5p128-r1",
        "smoke": "qwen35-grpo-base-start-selected-v5p128-r1-smoke",
        "smoke_output": "gs://rebecca_east5/afterpretraining/grpo-gsm8k/smoke/qwen35-base-selected-v5p128-r1",
        "checkpoint_metadata": "gs://rebecca_east5/afterpretraining/qwen35-gsm8k-20260911/qwen35-35b-a3b-base-gsm8k-sft-20260912-v5p16/conversion-attempt-2/0/_CHECKPOINT_METADATA",
        "portable_task": str(ROOT / "task-qwen-base.yaml"),
    },
    {
        "experiment": "qwen35-a3b-gsm8k-grpo-sft-start-20260912-r1",
        "resource": QUEUE + ":1",
        "tpu": "rebecca-jobman-suspended-refresh-east5a-v5p128-x2-20260905-r1-2",
        "config": "rl_gsm8k_qwen3_5_35b_a3b_sft_start.yml",
        "job_id": "qwen35-grpo-sft-start-selected-v5p128-r1",
        "smoke": "qwen35-grpo-sft-start-selected-v5p128-r1-smoke",
        "smoke_output": "gs://rebecca_east5/afterpretraining/grpo-gsm8k/smoke/qwen35-sft-selected-v5p128-r1",
        "checkpoint_metadata": "gs://rebecca_east5/afterpretraining/qwen35-gsm8k-20260911/qwen35-35b-a3b-base-gsm8k-sft-20260912-v5p16/training/qwen3.5-35b-a3b-base-gsm8k-sft-seed42-20260911/checkpoints/934/_CHECKPOINT_METADATA",
        "portable_task": str(ROOT / "task-qwen-sft.yaml"),
    },
)


def command(args, *, capture=False, timeout=600):
    return subprocess.run(args, check=True, text=True, capture_output=capture, timeout=timeout)


def gcloud(*args, capture=False, timeout=600):
    return command(["gcloud", *args], capture=capture, timeout=timeout)


def ssh(tpu, worker, remote, *, capture=False, timeout=600):
    return gcloud("compute", "tpus", "tpu-vm", "ssh", tpu,
                  f"--project={PROJECT}", f"--zone={ZONE}", f"--worker={worker}",
                  f"--command={remote}", capture=capture, timeout=timeout)


def atomic_text(path: Path, value: str) -> None:
    temporary = path.with_name(path.name + ".grpo-qwen.tmp")
    try:
        with temporary.open("x") as handle:
            os.chmod(temporary, 0o600)
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_inputs() -> dict[str, str]:
    files = {
        "source": ROOT / f"maxtext-{REVISION}.tar.gz",
        "assets": ROOT / "qwen-assets.tar.gz",
        "entry": ROOT / "external_entry.sh",
        "run": ROOT / "run_nonpathways.sh",
        "runtime_patch": ROOT / "runtime_patch.py",
        "tracked_entry": ROOT / "tracked_entry.py",
        "tpu_inference": ROOT / "tpu_inference-0.0.0.post2.tar.gz",
        "token": Path("/home/rebecca/.cache/huggingface/token"),
        "wandb_auth": Path("/home/rebecca/.netrc"),
    }
    if any(not path.is_file() or path.stat().st_size == 0 for path in files.values()):
        raise RuntimeError("A pinned launch payload input is absent or empty")
    if gcloud("storage", "buckets", "describe", "gs://rebecca_east5",
              "--format=value(location)", capture=True).stdout.strip() != "US-EAST5":
        raise RuntimeError("East5 artifact bucket location could not be verified")
    for run in RUNS:
        metadata = json.loads(gcloud("storage", "cat", run["checkpoint_metadata"], capture=True).stdout)
        if not metadata.get("item_handlers"):
            raise RuntimeError("Checkpoint metadata is incomplete: " + run["checkpoint_metadata"])
    return {name: sha256(path) for name, path in files.items()}


def stage_worker(run, worker: int, hashes: dict[str, str]) -> None:
    ssh(run["tpu"], worker, f"mkdir -p {ROOT}")
    sources = [
        ROOT / f"maxtext-{REVISION}.tar.gz",
        ROOT / "qwen-assets.tar.gz",
        ROOT / "external_entry.sh",
        ROOT / "run_nonpathways.sh",
        ROOT / "runtime_patch.py",
        ROOT / "tracked_entry.py",
        ROOT / "tpu_inference-0.0.0.post2.tar.gz",
        Path("/home/rebecca/.cache/huggingface/token"),
        Path("/home/rebecca/.netrc"),
    ]
    gcloud("compute", "tpus", "tpu-vm", "scp", *map(str, sources),
           f"{run['tpu']}:{ROOT}/", f"--project={PROJECT}", f"--zone={ZONE}",
           f"--worker={worker}", timeout=1200)
    checks = (
        f"set -Eeuo pipefail; cd {ROOT}; "
        f"test \"$(sha256sum maxtext-{REVISION}.tar.gz | cut -d' ' -f1)\" = {hashes['source']}; "
        f"test \"$(sha256sum qwen-assets.tar.gz | cut -d' ' -f1)\" = {hashes['assets']}; "
        f"test \"$(sha256sum external_entry.sh | cut -d' ' -f1)\" = {hashes['entry']}; "
        f"test \"$(sha256sum run_nonpathways.sh | cut -d' ' -f1)\" = {hashes['run']}; "
        f"test \"$(sha256sum runtime_patch.py | cut -d' ' -f1)\" = {hashes['runtime_patch']}; "
        f"test \"$(sha256sum tracked_entry.py | cut -d' ' -f1)\" = {hashes['tracked_entry']}; "
        f"test \"$(sha256sum tpu_inference-0.0.0.post2.tar.gz | cut -d' ' -f1)\" = {hashes['tpu_inference']}; "
        f"test \"$(sha256sum token | cut -d' ' -f1)\" = {hashes['token']}; "
        f"test \"$(sha256sum .netrc | cut -d' ' -f1)\" = {hashes['wandb_auth']}; "
        "mv -f token .hf-token; mv -f .netrc /home/rebecca/.netrc; "
        "chmod 700 external_entry.sh run_nonpathways.sh runtime_patch.py tracked_entry.py; "
        "chmod 600 .hf-token /home/rebecca/.netrc"
    )
    ssh(run["tpu"], worker, "bash -lc " + shlex.quote(checks))


def stage_all(hashes: dict[str, str]) -> None:
    futures = []
    with ThreadPoolExecutor(max_workers=16) as executor:
        for run in RUNS:
            for worker in range(16):
                futures.append(executor.submit(stage_worker, run, worker, hashes))
        for future in as_completed(futures):
            future.result()


def verify_idle(database: Database) -> dict[str, dict]:
    registry = load_registry(default_registry_path(database))
    snapshot = build_snapshot(database, registry)
    resources = {row["resource_id"]: row for row in snapshot["resources"]}
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = dict(zip(
            (run["resource"] for run in RUNS),
            executor.map(lambda run: probe_resource(database, resources[run["resource"]]), RUNS),
        ))
    if any(result.get("error") or result.get("workers_observed") != 16 for result in results.values()):
        raise RuntimeError("Fresh all-worker idle gate failed: " + json.dumps(results, sort_keys=True))
    return results


def claim_runs(database: Database, verification: dict[str, dict]):
    store = ExternalRuns(database)
    registry_path = default_registry_path(database)
    registry_payload = yaml.safe_load(registry_path.read_text()) or {"version": 1, "experiments": []}
    exact = {run["resource"]: database.resource_observation_identity(run["resource"]) for run in RUNS}
    snapshot = build_snapshot(database, load_registry(registry_path))
    resources = {row["resource_id"]: row for row in snapshot["resources"]}
    for run in RUNS:
        identity = exact[run["resource"]]
        if (not identity or identity.get("tpu_name") != run["tpu"]
                or identity.get("zone") != ZONE or identity.get("accelerator") != "v5p-128"):
            raise RuntimeError("Exact TPU identity changed before claim")
        if not capacity_script_sha256(database, resources[run["resource"]]):
            raise RuntimeError("Native owner is no longer a verified capacity holder")
        if time.time() - verification[run["resource"]]["observed_at"] >= 120:
            raise RuntimeError("Idle evidence expired before claim")
    owners = store.rows()
    if any(owner["state"] in ACTIVE and any(
            owner["resource_id"] == run["resource"] or owner["experiment_id"] == run["experiment"]
            for run in RUNS) for owner in owners):
        raise RuntimeError("A selected resource or experiment already has an active external owner")

    selected = {run["resource"] for run in RUNS}
    for experiment in registry_payload.get("experiments", []):
        experiment["assigned_resource_ids"] = [
            rid for rid in experiment.get("assigned_resource_ids", []) if rid not in selected
        ]
    ids = {experiment["id"] for experiment in registry_payload.get("experiments", [])}
    for run in RUNS:
        definition = {
            "id": run["experiment"],
            "title": "Qwen3.5 35B-A3B GSM8K GRPO · " + ("base start" if "base" in run["experiment"] else "SFT start"),
            "task_kind": "training",
            "portable_task": run["portable_task"],
            "compatible_accelerators": ["v5p-128"],
            "allowed_regions": ["us-east5"],
            "artifact_buckets": {"us-east5": ["rebecca_east5"]},
            "assigned_resource_ids": [run["resource"]],
            "priority": "high",
        }
        if run["experiment"] in ids:
            prior = next(item for item in registry_payload["experiments"] if item["id"] == run["experiment"])
            if prior != definition:
                raise RuntimeError("Existing experiment registry entry differs from launch contract")
        else:
            registry_payload.setdefault("experiments", []).append(definition)
    BoardRegistry.model_validate(registry_payload)

    mapping_path = database.root / "board-resource-assignments.json"
    mapping = json.loads(mapping_path.read_text()) if mapping_path.is_file() else {}
    for run in RUNS:
        mapping[run["resource"]] = {
            "experiment_id": run["experiment"],
            "identity": exact[run["resource"]],
            "observed_at": verification[run["resource"]]["observed_at"],
            "request_id": "user-grpo-qwen-pair-20260912-r1",
            "reason": "User-authorized GRPO launch after fresh all-worker idle proof on verified capacity hold",
        }
        database.register_experiment_shards(run["experiment"], ["gsm8k-grpo"])
    atomic_text(ROOT / "control-board-before-qwen-grpo.yaml", registry_path.read_text())
    atomic_text(registry_path, yaml.safe_dump(registry_payload, sort_keys=False))
    atomic_text(mapping_path, json.dumps(mapping, sort_keys=True, separators=(",", ":")) + "\n")

    claimed = {}
    for run in RUNS:
        claimed[run["experiment"]] = store.claim(
            run["experiment"], "gsm8k-grpo", run["resource"], expected_tpu_name=run["tpu"])
    return claimed


def launch_worker(run, worker: int, run_id: str | None = None, *, attempt: int = 1,
                  production_run_name: str = "", production_output: str = "") -> None:
    run_id = run_id or run["job_id"]
    log = ROOT / f"{run['job_id']}.worker-{worker}.log"
    status = ROOT / f"{run['job_id']}.worker-{worker}.status.json"
    pid = ROOT / f"{run['job_id']}.worker-{worker}.pid"
    launch = (
        "nohup env "
        f"TPU_NAME={shlex.quote(run['tpu'])} TPU_ZONE={ZONE} TPU_WORKER_COUNT=16 "
        f"JOBMAN_QUEUE_NAME={QUEUE} JOB_ID={shlex.quote(run['job_id'])} ATTEMPT={attempt} "
        f"BUCKET_MOUNT=/home/rebecca/bucket {ROOT}/tracked_entry.py "
        f"--log {log} --status {status} --run-id {shlex.quote(run_id)} "
        f"--job-id {shlex.quote(run['job_id'])} --worker {worker} --total-steps 233 "
        f"--wandb-project gsm8k-grpo-maxtext-tunix "
        f"--wandb-run-name {shlex.quote(production_run_name or run['job_id'])} -- "
        f"{ROOT}/external_entry.sh "
        f"{shlex.quote(run['tpu'])} {shlex.quote(run['config'])} {shlex.quote(run['smoke'])} "
        f"{shlex.quote(run['smoke_output'])} 16 {QUEUE} 4 "
        f"{shlex.quote(production_run_name)} {shlex.quote(production_output)} "
        f">/dev/null 2>&1 </dev/null & echo $! >{pid}"
    )
    ssh(run["tpu"], worker, "bash -lc " + shlex.quote(launch))


def launch_all(claimed) -> None:
    store = ExternalRuns(Database())
    try:
        with ThreadPoolExecutor(max_workers=32) as executor:
            futures = [executor.submit(launch_worker, run, worker,
                                       claimed[run["experiment"]]["run_id"])
                       for run in RUNS for worker in range(16)]
            for future in as_completed(futures):
                future.result()
        time.sleep(5)
        with ThreadPoolExecutor(max_workers=32) as executor:
            checks = []
            for run in RUNS:
                for worker in range(16):
                    pid = ROOT / f"{run['job_id']}.worker-{worker}.pid"
                    checks.append(executor.submit(
                        ssh, run["tpu"], worker,
                        f"test -s {pid} && kill -0 $(cat {pid})", timeout=120))
            for future in as_completed(checks):
                future.result()
    except Exception as exc:
        for run in RUNS:
            store.observe(claimed[run["experiment"]]["claim_token"], "UNKNOWN",
                          detail="Partial multihost setup launch requires reconciliation: " + str(exc)[-700:])
        raise
    for run in RUNS:
        store.observe(claimed[run["experiment"]]["claim_token"], "RUNNING",
                      detail="16 guarded non-Pathways MaxText-Tunix setup launchers accepted; optimizer progress not yet verified")


def main() -> None:
    if (ROOT / "qwen-pair-launch.json").exists():
        raise RuntimeError("Launch manifest already exists; inspect the existing attempt instead of duplicating it")
    hashes = validate_inputs()
    staged_path = ROOT / "qwen-pair-staged.json"
    if staged_path.exists():
        staged = json.loads(staged_path.read_text())
        if staged.get("payload_sha256") != hashes or staged.get("workers_verified") != 32:
            raise RuntimeError("Staging receipt does not match the current immutable payload")
    else:
        stage_all(hashes)
        atomic_text(staged_path, json.dumps({
            "completed_at": time.time(), "payload_sha256": hashes, "workers_verified": 32,
        }, indent=2, sort_keys=True) + "\n")
    database = Database()
    verification = verify_idle(database)
    with (database.root / "external-inference-controller.lock").open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with request_lock(database.root):
            claimed = claim_runs(database, verification)
        launch_all(claimed)
    manifest = {
        "created_at": time.time(),
        "revision": REVISION,
        "payload_sha256": hashes,
        "verification": verification,
        "runs": [{"experiment": run["experiment"], "resource": run["resource"],
                  "tpu": run["tpu"], "run_id": claimed[run["experiment"]]["run_id"],
                  "claim_token": claimed[run["experiment"]]["claim_token"]} for run in RUNS],
    }
    atomic_text(ROOT / "qwen-pair-launch.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
