"""One-shot bounded verifier for the three user-selected TPU slices."""
from concurrent.futures import ThreadPoolExecutor
import json

from jobman.board import build_snapshot, default_registry_path, load_registry
from jobman.board_probe import probe_resource
from jobman.database import Database


RESOURCE_IDS = (
    "suspended-refresh-east5a-v5p128-x2-20260905-r1:0",
    "suspended-refresh-east5a-v5p128-x2-20260905-r1:1",
)


def main() -> None:
    database = Database()
    registry = load_registry(default_registry_path(database))
    snapshot = build_snapshot(database, registry)
    resources = {
        row["resource_id"]: row
        for row in snapshot["resources"]
        if row["resource_id"] in RESOURCE_IDS
    }
    if set(resources) != set(RESOURCE_IDS):
        raise RuntimeError("One or more exact selected resource identities are absent")
    with ThreadPoolExecutor(max_workers=len(RESOURCE_IDS)) as executor:
        results = dict(zip(
            RESOURCE_IDS,
            executor.map(lambda rid: probe_resource(database, resources[rid]), RESOURCE_IDS),
        ))
    payload = json.loads((database.root / "board-worker-observations.json").read_text())
    receipts = {row["resource_id"]: row for row in payload["resources"]}
    summary = []
    for rid in RESOURCE_IDS:
        receipt = receipts[rid]
        workers = receipt.get("workers", [])
        summary.append({
            "resource_id": rid,
            "verification": results[rid],
            "workers": len(workers),
            "device_nonempty": sum(worker.get("device_pids") not in ([], None) for worker in workers),
            "device_unknown": sum(worker.get("device_pids") is None for worker in workers),
            "unclassified_workers": sum(bool(worker.get("processes")) for worker in workers),
            "executables": sorted({
                process.get("executable", "<missing>")
                for worker in workers
                for process in worker.get("processes", [])
            }),
        })
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
