"""Experiment-scoped recovery dispatch; no remote actions."""
from pathlib import Path
from types import SimpleNamespace
import pytest
import rlvr_recovery as r
import fleet_dispatch as fleet


def test_adapters_keep_independent_plan_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(r.common, 'local', lambda p: Path(p))
    db = SimpleNamespace(root=tmp_path)
    east = r.Adapter(db)
    europe = r.Adapter(db, experiment_id=r.EUROPE_EXPERIMENT)
    assert east.plan_path == r.PLAN
    assert europe.plan_path == r.EUROPE_PLAN
    assert east.experiment_id != europe.experiment_id
    assert r.EXPERIMENT == 'posttraining88k-rlvr-grpo-20260905'
    with pytest.raises(r.Blocked, match='Unknown'):
        r.Adapter(db, experiment_id='unregistered')


def test_europe_tick_selects_only_europe_inventory(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(r, 'inventory', lambda db, experiment_id: seen.append(experiment_id) or (None, {}))
    r.tick(SimpleNamespace(root=tmp_path), adapter=object(), experiment_id=r.EUROPE_EXPERIMENT)
    assert seen == [r.EUROPE_EXPERIMENT]


def test_fleet_routes_europe_to_rlvr(monkeypatch):
    resource = {'experiment_id': r.EUROPE_EXPERIMENT}
    monkeypatch.setattr(r, 'capability', lambda value: (r.EUROPE_ADAPTER, None))
    assert fleet.capability(resource) == (r.EUROPE_ADAPTER, None)


def test_recovery_region_gate_precedes_payload_reads():
    source = r.RECOVERY_SELECTOR
    assert source.index("bucket.location.lower()!=zone.rsplit('-',1)[0]") < source.index('download_as_bytes')
    assert "bucket_name!='rebecca_europe_west4'" in source
    assert 'list_blobs' not in source
