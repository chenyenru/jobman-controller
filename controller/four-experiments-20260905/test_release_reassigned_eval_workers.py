from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, "/home/rebecca/repo/jobman")

import release_reassigned_eval_workers as release_workers


RESOURCE_ID = "olmo3-v6e8-retry4-east5b-20260826:2"


class FakeDatabase:
    def __init__(self, identity):
        self.identity = identity

    def resource_observation_identity(self, resource_id):
        assert resource_id == RESOURCE_ID
        return dict(self.identity)


class FakeStore:
    def __init__(self, rows):
        self._rows = rows

    def rows(self):
        return copy.deepcopy(self._rows)


def adapter():
    spec = release_workers.TARGETS[RESOURCE_ID]
    identity = {key: value for key, value in spec["identity"].items()
                if key != "resource_id"}
    run = {
        "run_id": spec["run_id"],
        "claim_token": spec["run_id"],
        "resource_id": RESOURCE_ID,
        "experiment_id": spec["experiment_id"],
        "shard_id": spec["shard_id"],
        "tpu_name": identity["tpu_name"],
        "zone": identity["zone"],
        "state": "RUNNING",
    }
    producer = {
        "external_run_id": run["run_id"],
        "resource_id": RESOURCE_ID,
        "tpu_name": identity["tpu_name"],
        "zone": identity["zone"],
        "worker_index": 0,
        "pid": 100,
        "pid_start_ticks": "200",
        "boot_id": "00000000-0000-0000-0000-000000000000",
        "shared_worker_sha256": "a" * 64,
    }
    run["detail"] = json.dumps({
        "run_kind": "shared-shard-worker",
        "run_id": run["run_id"],
        "workers": [{"worker_index": 0, "expected_processes": [
            {"state": "PRESENT", "identity": producer}]}],
    })
    value = release_workers.Release(FakeDatabase(identity))
    value.store = FakeStore([run])
    return value


def test_resolve_requires_the_pinned_jobman_resource_and_run_pair():
    release = adapter()
    target = release.resolve(RESOURCE_ID)
    assert target["run"]["run_id"] == release_workers.TARGETS[RESOURCE_ID]["run_id"]

    release.store._rows[0]["shard_id"] = "different-shard"
    with pytest.raises(RuntimeError, match="external run identity changed"):
        release.resolve(RESOURCE_ID)

    release = adapter()
    release.db.identity["generation"] += 1
    with pytest.raises(RuntimeError, match="resource identity changed"):
        release.resolve(RESOURCE_ID)


def test_apply_rechecks_jobman_and_cloud_before_termination(monkeypatch):
    release = adapter()
    target = release.resolve(RESOURCE_ID)
    observed = {"boot_id": "boot", "processes": [{"pid": 11}]}
    calls = []
    statuses = iter([
        {"idle": False, "processes": [{"pid": 11}], "device_pids": [11]},
        {"idle": True, "processes": [], "device_pids": []},
    ])
    now = [1000.0]

    original_resolve = release.resolve

    def resolve(resource_id):
        calls.append("jobman")
        return original_resolve(resource_id)

    def cloud(current):
        calls.append("cloud")
        return {"state": "READY"}

    def ssh(current, action, expected=None):
        calls.append(action)
        if action == "terminate":
            assert expected is observed
            return {"signaled": [11]}
        assert action == "status"
        assert expected is observed
        return next(statuses)

    def sleep(seconds):
        assert 0 < seconds <= 5
        now[0] += seconds

    monkeypatch.setattr(release, "resolve", resolve)
    monkeypatch.setattr(release, "cloud", cloud)
    monkeypatch.setattr(release, "ssh", ssh)
    release.clock = lambda: now[0]
    release.sleep = sleep

    result = release.apply(target, observed, 30)

    assert calls[:3] == ["jobman", "cloud", "terminate"]
    assert calls[3:] == ["status", "status"]
    assert result["device_idle"] is True
    assert result["completed_shards_preserved"] is True


def test_assignment_drift_prevents_any_cloud_or_signal_call(monkeypatch):
    release = adapter()
    target = release.resolve(RESOURCE_ID)
    changed = copy.deepcopy(target)
    changed["run"]["claim_token"] = "different-owner"
    remote_calls = []

    monkeypatch.setattr(release, "resolve", lambda _: changed)
    monkeypatch.setattr(release, "cloud", lambda _: remote_calls.append("cloud"))
    monkeypatch.setattr(release, "ssh", lambda *args: remote_calls.append("ssh"))

    with pytest.raises(RuntimeError, match="assignment changed"):
        release.apply(target, {"boot_id": "boot", "processes": []}, 0)
    assert remote_calls == []


def test_cloud_check_rejects_non_ready_or_wrong_shape_before_ssh():
    release = adapter()
    target = release.resolve(RESOURCE_ID)

    class Result:
        returncode = 0
        stderr = ""
        stdout = '{"name":"wrong","state":"READY","acceleratorType":"v6e-8","networkEndpoints":[{}]}'

    release.runner = lambda *args, **kwargs: Result()
    with pytest.raises(RuntimeError, match="not the exact READY v6e-8 node"):
        release.cloud(target)


def test_missing_registered_shared_producer_blocks_resolution():
    release = adapter()
    run = release.store._rows[0]
    detail = json.loads(run["detail"])
    detail["workers"][0]["expected_processes"][0]["state"] = "ABSENT"
    run["detail"] = json.dumps(detail)

    with pytest.raises(RuntimeError, match="shared-producer identity is unavailable"):
        release.resolve(RESOURCE_ID)


def test_registered_idle_worker_needs_no_signal(monkeypatch):
    release = adapter()
    run = release.store._rows[0]
    detail = json.loads(run["detail"])
    worker = detail["workers"][0]
    worker.update(expected_processes=[], processes=[], device_pids=[], idle=True,
                  assigned_work_active=False)
    run["detail"] = json.dumps(detail)
    target = release.resolve(RESOURCE_ID)
    assert target["producer"] is None
    calls = []

    monkeypatch.setattr(release, "cloud", lambda _: calls.append("cloud"))
    monkeypatch.setattr(release, "ssh", lambda *args: {
        "idle": True, "processes": [], "device_pids": [], "marked_pids": []})
    result = release.apply(target, {"idle": True, "processes": []}, 0)

    assert result["signaled"] == []
    assert result["device_idle"] is True
    assert calls == ["cloud"]
