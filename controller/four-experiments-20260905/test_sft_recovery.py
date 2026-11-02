"""Meaningful ownership, freshness, topology, and recovery-policy checks."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, "/home/rebecca/repo/jobman")

import sft_recovery as recovery
from jobman.database import Database
from jobman.external import ExternalRuns


def make_database(tmp_path, accelerator="v6e-8"):
    database = Database(tmp_path / "db")
    database.register_queue(
        name="q",
        config_path="/q.yaml",
        config_hash="a",
        config_json=json.dumps({"tpu": {
            "project": "vision-mix", "zone": "us-east5-b", "accelerator": accelerator,
        }}),
    )
    database.ensure_resources("q", 1, user="test")
    return database


def target(database, experiment_id, accelerator, **changes):
    value = {
        "resource_id": "q:0",
        "tpu_name": database.resource("q:0")["tpu_name"],
        "project": "vision-mix",
        "zone": "us-east5-b",
        "region": "us-east5",
        "accelerator": accelerator,
        "experiment_id": experiment_id,
        "lifecycle": "ACTIVE",
        "capacity_hold": True,
        "job_status": "RUNNING",
    }
    value.update(changes)
    return value


def exact_hf_resume(resource, prior, *, step=100):
    spec = recovery.SPECS[resource["experiment_id"]]
    return {
        "mode": "huggingface", "transport": "direct-hugging-face", "gcs_access": False,
        "producer_run_id": prior["run_id"], "producer_claim_token": prior["claim_token"],
        "profile": spec["profile"], "repo_id": recovery.checkpoint_repo_id(
            spec["final_repo"] + "-full-state-recovery", prior["run_id"], step
        ),
        "revision": "b" * 40, "optimizer_step": step,
        "process_count": spec["workers"], "source_manifest_sha256": "c" * 64,
        "checkpoint_path_prefix": "workers", "checkpoint_manifest_path": "manifest.json",
        "checkpoint_manifest_sha256": "d" * 64,
        "pointer_repo_id": recovery.recovery_pointer_repo_id(
            spec["final_repo"] + "-full-state-recovery", prior["run_id"]
        ),
        "pointer_revision": "e" * 40,
        "pointer_path": "latest-recovery.json",
        "pointer_manifest_sha256": "f" * 64,
    }


class FakeAdapter:
    def __init__(self, clock, *, fail_launch=False, resume=None):
        self.now = lambda: clock[0]
        self.fail_launch = fail_launch
        self.resume = resume
        self.launches = []
        self.observations = {}

    def guard(self, resource, run=None):
        return resource

    def cloud(self, resource):
        return {"state": "READY", "observed_at": self.now()}

    def trusted_launcher(self):
        return Path("/trusted-launcher"), "a" * 64

    def probe(self, resource, **kwargs):
        process_count = recovery.SPECS[resource["experiment_id"]]["workers"]
        result = {
            "state": "ABSENT",
            "observed_at": self.now(),
            "resource": recovery._identity(resource),
            "workers": [{"index": index, "runtime_free_bytes": 32 * 1024**3}
                        for index in range(process_count)],
        }
        if self.resume is not None:
            result["resume"] = self.resume
        return result

    def resume_from_probe(self, value, history):
        return recovery.Adapter.resume_from_probe(value, history)

    def launch(self, resource, run, history, preflight):
        self.launches.append(run)
        if self.fail_launch:
            raise RuntimeError("dispatch transport became uncertain")

    def observe(self, resource, run):
        return self.observations.get(run["run_id"], {
            "state": "UNKNOWN", "observed_at": self.now(),
        })


@pytest.mark.parametrize(("experiment", "accelerator", "allowed", "message"), [
    (recovery.OLMO_EXPERIMENT, "v6e-32", True, None),
    (recovery.OLMO_EXPERIMENT, "v6e-8", False, "requires exactly v6e-32"),
    (recovery.GEMMA_EXPERIMENT, "v6e-8", True, None),
    (recovery.GEMMA_IT_EXPERIMENT, "v6e-8", True, None),
    (recovery.GEMMA_EXPERIMENT, "v6e-32", False, "requires exactly v6e-8"),
    (recovery.GEMMA_EXPERIMENT, "v5p-8", False, "will not autolaunch"),
])
def test_only_validated_topologies_can_autolaunch(experiment, accelerator, allowed, message):
    name, reason = recovery.capability({
        "experiment_id": experiment, "accelerator": accelerator, "project": "vision-mix",
    })
    assert bool(name) is allowed
    if message:
        assert message in reason


def test_missing_capacity_hold_fails_before_cloud_or_claim(tmp_path, monkeypatch):
    database = make_database(tmp_path)
    resource = target(database, recovery.GEMMA_EXPERIMENT, "v6e-8", capacity_hold=False)
    database.set_experiment_lifecycle(recovery.GEMMA_EXPERIMENT, "ACTIVE")
    monkeypatch.setattr(recovery, "inventory", lambda db: {"q:0": resource})
    adapter = recovery.Adapter(database, launcher=tmp_path / "absent.py")
    monkeypatch.setattr(adapter, "cloud", lambda resource: pytest.fail("cloud must not be called"))

    rows = recovery.tick(database, launch=True, adapter=adapter)

    assert rows[-1]["status"] == "BLOCKED"
    assert "Capacity-hold job is not RUNNING" in rows[-1]["reason"]
    assert ExternalRuns(database).rows() == []


def test_uncertain_launch_keeps_one_exclusive_claim(tmp_path, monkeypatch):
    database = make_database(tmp_path)
    resource = target(database, recovery.GEMMA_EXPERIMENT, "v6e-8")
    database.set_experiment_lifecycle(recovery.GEMMA_EXPERIMENT, "ACTIVE")
    monkeypatch.setattr(recovery, "inventory", lambda db: {"q:0": resource})
    clock = [1_000.0]
    adapter = FakeAdapter(clock, fail_launch=True)

    first = recovery.tick(database, launch=True, adapter=adapter)
    second = recovery.tick(database, launch=True, adapter=adapter)

    assert first[-1]["status"] == "UNKNOWN"
    assert len(adapter.launches) == 1
    runs = ExternalRuns(database).rows(recovery.GEMMA_EXPERIMENT)
    assert len(runs) == 1 and runs[0]["state"] == "UNKNOWN"
    assert second[0]["run_id"] == runs[0]["run_id"]


def test_cross_experiment_external_owner_fences_resource(tmp_path, monkeypatch):
    database = make_database(tmp_path)
    resource = target(database, recovery.GEMMA_EXPERIMENT, "v6e-8")
    database.set_experiment_lifecycle(recovery.GEMMA_EXPERIMENT, "ACTIVE")
    database.set_experiment_lifecycle("other-training", "ACTIVE")
    database.register_experiment_shards("other-training", ["full"])
    ExternalRuns(database).claim("other-training", "full", "q:0")
    monkeypatch.setattr(recovery, "inventory", lambda db: {"q:0": resource})
    adapter = FakeAdapter([1_000.0])

    rows = recovery.tick(database, launch=True, adapter=adapter)

    assert rows[-1]["status"] == "BUSY_EXTERNAL_CLAIM"
    assert not adapter.launches
    assert ExternalRuns(database).rows(recovery.GEMMA_EXPERIMENT) == []


def test_lost_run_requires_exact_hf_optimizer_receipt_before_reclaim(tmp_path, monkeypatch):
    database = make_database(tmp_path)
    resource = target(database, recovery.GEMMA_EXPERIMENT, "v6e-8")
    database.set_experiment_lifecycle(recovery.GEMMA_EXPERIMENT, "ACTIVE")
    shard = recovery.shard_for(recovery.GEMMA_EXPERIMENT)
    database.register_experiment_shards(recovery.GEMMA_EXPERIMENT, [shard])
    store = ExternalRuns(database)
    prior = store.claim(recovery.GEMMA_EXPERIMENT, shard, "q:0", now=0)
    store.observe(prior["claim_token"], "ABSENT", now=700)
    store.observe(prior["claim_token"], "ABSENT", now=731)
    assert store.rows(recovery.GEMMA_EXPERIMENT)[0]["state"] == "LOST"
    monkeypatch.setattr(recovery, "inventory", lambda db: {"q:0": resource})
    clock = [800.0]
    adapter = FakeAdapter(clock)

    blocked = recovery.tick(database, launch=True, adapter=adapter)
    assert blocked[-1]["status"] == "BLOCKED"
    assert "optimizer checkpoint receipt" in blocked[-1]["reason"]
    assert len(store.rows(recovery.GEMMA_EXPERIMENT)) == 1

    adapter.resume = exact_hf_resume(resource, prior)
    launched = recovery.tick(database, launch=True, adapter=adapter)
    assert launched[-1]["status"] == "LAUNCHING"
    assert len(adapter.launches) == 1
    assert len(store.rows(recovery.GEMMA_EXPERIMENT)) == 2


def test_lost_preproduction_claim_can_retry_fresh_only_with_complete_bound_receipt():
    history = [{"run_id": "a" * 32, "claim_token": "b" * 32, "state": "LOST"}]
    receipt = {
        "producer_run_id": "a" * 32, "claim_token": "b" * 32,
        "phase": "PREFLIGHT", "preflight_marker_present": False,
        "worker_count": 1, "worker_receipt_sha256": ["c" * 64],
    }
    receipt["manifest_sha256"] = recovery.sha256(recovery.canonical(receipt))
    probe = {"workers": [{"index": 0}], "failed_before_production": receipt,
             "preproduction_failure_ambiguous": False}

    resume = recovery.Adapter.resume_from_probe(probe, history)

    assert resume == {"mode": "fresh", "optimizer_step": 0, "retry_of": "a" * 32,
                      "failed_before_production": receipt}
    bad = {**receipt, "phase": "TRAINING"}
    bad["manifest_sha256"] = recovery.sha256(recovery.canonical(
        {key: item for key, item in bad.items() if key != "manifest_sha256"}
    ))
    with pytest.raises(recovery.Blocked, match="invalid or incomplete"):
        recovery.Adapter.resume_from_probe({**probe, "failed_before_production": bad}, history)
    with pytest.raises(recovery.Blocked, match="ambiguous"):
        recovery.Adapter.resume_from_probe({**probe, "preproduction_failure_ambiguous": True}, history)


def test_lost_checkpoint_publication_failure_never_silently_recomputes():
    run_id = "a" * 32
    history = [{
        "run_id": run_id,
        "claim_token": "b" * 32,
        "state": "LOST",
        "runtime_failure": "RuntimeError: periodic HF recovery upload failed for worker 0",
    }]
    idle_probe = {
        "workers": [{"index": 0, "device_idle": True}],
        "preproduction_failure_ambiguous": True,
    }

    with pytest.raises(recovery.Blocked, match="step-zero authorization"):
        recovery.Adapter.resume_from_probe(idle_probe, history)

    history[0]["runtime_failure"] = "RuntimeError: arbitrary trainer crash"
    with pytest.raises(recovery.Blocked, match="ambiguous"):
        recovery.Adapter.resume_from_probe(idle_probe, history)


def test_claim_lost_before_accepted_launch_receipt_can_retry_fresh(tmp_path):
    database = make_database(tmp_path)
    adapter = recovery.Adapter(database)
    lost = {"state": "LOST", "run_id": "a" * 32}

    assert adapter.recovery_history([lost]) == []

    attempt = adapter.root / lost["run_id"] / "launch-context.json"
    attempt.parent.mkdir(parents=True)
    attempt.write_text("{}\n")
    assert adapter.recovery_history([lost]) == []

    receipt = adapter.root / lost["run_id"] / "launch-receipt.json"
    receipt.write_text("{}\n")
    assert adapter.recovery_history([lost]) == [lost]


@pytest.mark.parametrize("cloud_state", ["NOT_FOUND", "PREEMPTED"])
def test_terminal_cloud_state_is_positive_run_absence(tmp_path, monkeypatch, cloud_state):
    database = make_database(tmp_path)
    adapter = recovery.Adapter(database, now=lambda: 1234.0)
    resource = target(database, recovery.GEMMA_EXPERIMENT, "v6e-8")
    monkeypatch.setattr(
        adapter, "cloud", lambda value: {"state": cloud_state, "observed_at": 1234.0}
    )
    monkeypatch.setattr(adapter, "probe", lambda *args, **kwargs: pytest.fail("no SSH probe"))

    observed = adapter.observe(resource, {"claim_token": "a" * 32})

    assert observed["state"] == "ABSENT"
    assert observed["cloud"]["state"] == cloud_state


def test_probe_rejects_stale_or_non_hf_receipt(tmp_path, monkeypatch):
    database = make_database(tmp_path)
    resource = target(database, recovery.GEMMA_EXPERIMENT, "v6e-8")
    adapter = recovery.Adapter(database, launcher=tmp_path / "unused.py", now=lambda: 1_000.0)
    worker = {"index": 0, "observed_at": 999.0, "device_idle": True}
    base = {
        "contract": recovery.CONTRACT,
        "resource": recovery._identity(resource),
        "transport": "direct-hugging-face",
        "gcs_access": False,
        "normalization": "none",
        "dataset": {"repo_id": recovery.DATASET_REPO,
                    "revision": recovery.DATASET_REVISION,
                    "parquet_sha256": recovery.DATASET_PARQUET_SHA256},
        "state": "ABSENT",
        "observed_at": 999.0,
        "workers": [worker],
    }
    monkeypatch.setattr(adapter, "_invoke", lambda *args, **kwargs: dict(base))
    assert adapter.probe(resource, launcher=Path("/trusted"), launcher_sha256="a" * 64)["state"] == "ABSENT"

    base["observed_at"] = 800.0
    with pytest.raises(recovery.Blocked, match="stale"):
        adapter.probe(resource, launcher=Path("/trusted"), launcher_sha256="a" * 64)
    base["observed_at"] = 999.0
    base["transport"] = "gs://forbidden"
    with pytest.raises(recovery.Blocked, match="direct Hugging Face"):
        adapter.probe(resource, launcher=Path("/trusted"), launcher_sha256="a" * 64)
    base["transport"] = "direct-hugging-face"
    base["dataset"] = {**base["dataset"], "revision": "c" * 40}
    with pytest.raises(recovery.Blocked, match="exact pinned"):
        adapter.probe(resource, launcher=Path("/trusted"), launcher_sha256="a" * 64)


def test_running_probe_requires_exact_claimed_scope_and_lingering(tmp_path, monkeypatch):
    database = make_database(tmp_path)
    resource = target(database, recovery.GEMMA_EXPERIMENT, "v6e-8")
    adapter = recovery.Adapter(database, launcher=tmp_path / "unused.py", now=lambda: 1_000.0)
    token = "b" * 32
    run = {"run_id": "a" * 32, "claim_token": token, "resource_id": resource["resource_id"],
           "tpu_name": resource["tpu_name"], "zone": resource["zone"], "created_at": 900.0}
    value = {
        "contract": recovery.CONTRACT,
        "resource": recovery._identity(resource),
        "transport": "direct-hugging-face",
        "gcs_access": False,
        "normalization": "none",
        "dataset": {"repo_id": recovery.DATASET_REPO,
                    "revision": recovery.DATASET_REVISION,
                    "parquet_sha256": recovery.DATASET_PARQUET_SHA256},
        "state": "RUNNING",
        "claim_token": token,
        "observed_at": 999.0,
        "workers": [{"index": 0, "observed_at": 999.0, "device_idle": False,
                     "claim_token": token, "assigned_work_active": True,
                     "linger_enabled": False}],
    }
    monkeypatch.setattr(adapter, "_invoke", lambda *args, **kwargs: dict(value))

    with pytest.raises(recovery.Blocked, match="lingering is disabled"):
        adapter.probe(resource, run=run,
                      launcher=Path("/trusted"), launcher_sha256="a" * 64)
    value["workers"][0]["linger_enabled"] = True
    assert adapter.probe(resource, run=run,
                         launcher=Path("/trusted"), launcher_sha256="a" * 64)["state"] == "RUNNING"


def test_tick_persists_publication_failure_in_external_run_detail(tmp_path, monkeypatch):
    database = make_database(tmp_path)
    resource = target(database, recovery.GEMMA_EXPERIMENT, "v6e-8")
    database.set_experiment_lifecycle(recovery.GEMMA_EXPERIMENT, "ACTIVE")
    shard = recovery.shard_for(recovery.GEMMA_EXPERIMENT)
    database.register_experiment_shards(recovery.GEMMA_EXPERIMENT, [shard])
    store = ExternalRuns(database)
    run = store.claim(recovery.GEMMA_EXPERIMENT, shard, "q:0", now=900.0)
    monkeypatch.setattr(recovery, "inventory", lambda db: {"q:0": resource})
    adapter = FakeAdapter([1_000.0])
    adapter.observations[run["run_id"]] = {
        "state": "ABSENT", "observed_at": 1_000.0,
        "publication_failure": "RuntimeError: public upload failed",
        "publication_stage": {
            "version": 1, "run_id": run["run_id"],
            "profile": "gemma3-1b-pt-posttraining98k", "step": 50,
            "stage": "MODEL_SERIALIZATION_UPLOAD_STARTED", "observed_at": 999.0,
        },
        "runtime_failure": "RuntimeError: trainer exited before publication",
    }

    recovery.tick(database, adapter=adapter)

    current = next(row for row in store.rows(recovery.GEMMA_EXPERIMENT)
                   if row["run_id"] == run["run_id"])
    assert json.loads(current["detail"])["publication_failure"] == (
        "RuntimeError: public upload failed"
    )
    assert json.loads(current["detail"])["publication_stage"]["stage"] == (
        "MODEL_SERIALIZATION_UPLOAD_STARTED"
    )
    assert json.loads(current["detail"])["runtime_failure"] == (
        "RuntimeError: trainer exited before publication"
    )


@pytest.mark.parametrize('free', [None, True, -1, 32 * 1024**3 - 1])
def test_insufficient_or_unknown_disk_never_creates_a_claim(tmp_path, monkeypatch, free):
    database = make_database(tmp_path)
    resource = target(database, recovery.GEMMA_EXPERIMENT, 'v6e-8')
    database.set_experiment_lifecycle(recovery.GEMMA_EXPERIMENT, 'ACTIVE')
    monkeypatch.setattr(recovery, 'inventory', lambda db: {'q:0': resource})
    adapter = FakeAdapter([1000.0])
    original_probe = adapter.probe
    def probe(*args, **kwargs):
        result = original_probe(*args, **kwargs)
        result['workers'][0]['runtime_free_bytes'] = free
        return result
    adapter.probe = probe
    for _ in range(2):
        rows = recovery.tick(database, launch=True, adapter=adapter)
        assert rows[-1]['status'] == 'BLOCKED'
        assert 'disk' in rows[-1]['reason']
    assert not adapter.launches
    assert not ExternalRuns(database).rows()


def test_launch_failure_survives_absence_observations(tmp_path, monkeypatch):
    database = make_database(tmp_path)
    resource = target(database, recovery.GEMMA_EXPERIMENT, 'v6e-8')
    database.set_experiment_lifecycle(recovery.GEMMA_EXPERIMENT, 'ACTIVE')
    monkeypatch.setattr(recovery, 'inventory', lambda db: {'q:0': resource})
    adapter = FakeAdapter([1000.0], fail_launch=True)
    recovery.tick(database, launch=True, adapter=adapter)
    run = ExternalRuns(database).rows()[0]
    adapter.observations[run['run_id']] = {'state': 'ABSENT', 'observed_at': 1100.0}
    rows = recovery.tick(database, launch=True, adapter=adapter)
    assert rows[0]['reason'] == 'dispatch transport became uncertain'
    assert json.loads(ExternalRuns(database).rows()[0]['detail'])['launch_failure'] == rows[0]['reason']
    assert len(adapter.launches) == 1


def test_launch_error_survives_failed_probe(tmp_path, monkeypatch):
    database = make_database(tmp_path)
    resource = target(database, recovery.GEMMA_EXPERIMENT, 'v6e-8')
    database.set_experiment_lifecycle(recovery.GEMMA_EXPERIMENT, 'ACTIVE')
    monkeypatch.setattr(recovery, 'inventory', lambda db: {'q:0': resource})
    adapter = FakeAdapter([1000.0], fail_launch=True)
    recovery.tick(database, launch=True, adapter=adapter)
    def failed_probe(*args):
        raise RuntimeError('SSH timed out')
    adapter.observe = failed_probe
    recovery.tick(database, launch=True, adapter=adapter)
    run = ExternalRuns(database).rows()[0]
    detail = json.loads(run['detail'])
    assert detail['launch_failure'] == 'dispatch transport became uncertain'
    assert detail['observation_failure'] == 'SSH timed out'
    assert run['state'] == 'UNKNOWN'
    assert len(adapter.launches) == 1
