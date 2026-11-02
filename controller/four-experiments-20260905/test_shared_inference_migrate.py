"""Migration barriers matter: unknown observations must not trigger signals."""
import base64
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import tempfile

import shared_inference_migrate as migration
from shared_chunks import SharedChunks, canonical, digest
from test_shared_chunks import manifest, result


class FakeMigration(migration.Migration):
    def __init__(self, root):
        self.root = Path(root)
        self.journal_path = self.root / "migration.json"
        self.now = 1000.0
        self.clock = lambda: self.now
        self.sleep = self.advance
        self.ledger = SimpleNamespace(check_integrity=lambda: None)
        self.signals = []
        self.stopped = set()
        self.snapshots = 0
        self.fail_at = None
        self.mutate_at = None
        self.fail_retention_after_signal = False
        self.release_events = []
        self.targets = [dict(step=20 if i < 2 else 40, kind="canonical" if i % 2 == 0 else "v4",
                             run=dict(claim_token=str(i), run_id=str(i), experiment_id="exp", state="RUNNING",
                                      tpu_name="tpu-" + str(i), resource_id="r:" + str(i))) for i in range(4)]
        self.run_rows = {str(i): dict(target["run"]) for i, target in enumerate(self.targets)}
        self.store = SimpleNamespace(rows=lambda *args: list(self.run_rows.values()), observe=self.observe)

    def advance(self, seconds):
        self.now += seconds

    def resolve(self):
        return copy.deepcopy(self.targets)

    def snapshot(self, target, expected=None):
        self.snapshots += 1
        if self.fail_at == self.snapshots:
            raise RuntimeError("SSH observation unknown")
        token = target["run"]["claim_token"]
        stopped = token in self.stopped
        ticks = "200" if self.mutate_at == self.snapshots else "100"
        return dict(boot_id="boot", processes=[] if stopped else [dict(pid=50 + int(token), start_ticks=ticks)],
                    device_pids=[] if stopped else [50 + int(token)], idle=stopped,
                    legacy_idle=stopped, legacy_state="ABSENT" if stopped else "RUNNING",
                    observed_at=self.now, manifest={}, generation="gen", available=[0], generated_count=8)

    def retain_all(self, target, observation):
        if self.fail_retention_after_signal and self.signals:
            raise RuntimeError("durable final retention failed")
        return dict(retained=8, directory="local")

    def import_all(self, targets):
        return [dict(imported=1)]

    def call(self, target, action, observation):
        assert action == "stop"
        token = target["run"]["claim_token"]
        self.signals.append(token)
        self.stopped.add(token)
        return dict(signaled=[50 + int(token)])

    def observe(self, token, state, *, detail, now):
        assert state == "ABSENT"
        row = self.run_rows[token]
        self.release_events.append((token, now))
        if row.get("absent_since") is None:
            row["absent_since"] = now
            row["state"] = "UNKNOWN"
        elif now - row["absent_since"] >= 30:
            row["state"] = "LOST"
        return row


class MigrationSafetyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.runner = FakeMigration(self.tmp.name)
        self.patcher = patch.object(migration, "atomic", lambda path, value: Path(path).write_text(json.dumps(value)))
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def test_one_unknown_preflight_means_no_signals_anywhere(self):
        self.runner.fail_at = 4
        with self.assertRaises(RuntimeError):
            self.runner.apply()
        self.assertEqual(self.runner.signals, [])
        self.assertFalse((self.runner.root / "control.json").exists())

    def test_pid_reuse_at_global_presignal_barrier_stops_nothing(self):
        # Four successful initial preflights, then third identity changes in
        # the second all-worker barrier. Even workers1/2 must remain untouched.
        self.runner.mutate_at = 7
        with self.assertRaises(RuntimeError):
            self.runner.apply()
        self.assertEqual(self.runner.signals, [])

    def test_final_retention_failure_never_releases_or_enables(self):
        self.runner.fail_retention_after_signal = True
        with self.assertRaises(RuntimeError):
            self.runner.apply()
        self.assertEqual(len(self.runner.signals), 4)
        self.assertEqual(self.runner.release_events, [])
        self.assertFalse((self.runner.root / "control.json").exists())

    def test_success_needs_two_absences_and_final_retention(self):
        done = self.runner.apply()
        self.assertEqual(done["phase"], "ENABLED")
        self.assertEqual(self.runner.signals, ["0", "1", "2", "3"])
        for token in self.runner.signals:
            times = [at for seen, at in self.runner.release_events if seen == token]
            self.assertEqual(len(times), 2)
            self.assertGreaterEqual(times[1] - times[0], 30)
        self.assertTrue(json.loads((self.runner.root / "control.json").read_text())["enabled"])

    def test_partial_stop_can_resume_without_resignaling_acknowledged_process(self):
        original = self.runner.call
        def interrupted(target, action, observation):
            if target["run"]["claim_token"] == "2":
                raise RuntimeError("transport failed before knowing signal result")
            return original(target, action, observation)
        self.runner.call = interrupted
        with self.assertRaises(RuntimeError):
            self.runner.apply()
        self.assertEqual(self.runner.signals, ["0", "1"])
        self.runner.call = original
        self.runner.apply()
        self.assertEqual(self.runner.signals, ["0", "1", "2", "3"])


class RetentionTests(unittest.TestCase):
    def test_prefix_cache_mismatch_quarantines_only_covered_duplicates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            spec = manifest()
            spec["checkpoint_identity"].update(model_revision=migration.common.REVISIONS[20], enable_prefix_caching=False, tool_parser=None,
                olmo3_fp32_rmsnorm_compatibility_patch="easydel-0.3-olmo3-rmsnorm-fp32-20260818-v1")
            other = copy.deepcopy(spec)
            other["checkpoint_identity"].update(axis_dims=[4, 1], enable_prefix_caching=True)
            del other["checkpoint_identity"]["tool_parser"]
            runner = object.__new__(migration.Migration)
            runner.root = root
            runner.ledger = SharedChunks(root / "ledger")
            targets = []
            for kind, producer in [("canonical", spec), ("v4", other)]:
                directory = root / kind
                directory.mkdir()
                (directory / "manifest.json").write_bytes(canonical(producer))
                data = result(producer, 0)
                (directory / "predictions-000000.jsonl").write_bytes(data)
                (directory / "predictions-000000.provenance.json").write_bytes(canonical({"sha256": digest(data), "run_id": kind}))
                targets.append(dict(step=20, kind=kind, run=dict(experiment_id="exp", run_id=kind,
                    resource_id=kind, tpu_name=kind, zone="zone"), observation=dict(manifest=producer,
                    generation="generation", boot_id="boot", processes=[])))
            runner.cache = lambda target, generation: root / target["kind"]
            imported = runner.import_all(targets)
            self.assertEqual(imported[1]["quarantined_predictions"], 8)
            self.assertEqual(runner.ledger.status("exp")["completed"], 8)
            receipt = json.loads(Path(imported[1]["quarantine_receipt"]).read_bytes())
            self.assertTrue(receipt["original_producer_manifest"]["checkpoint_identity"]["enable_prefix_caching"])
            self.assertNotIn("tool_parser", receipt["original_producer_manifest"]["checkpoint_identity"])
            self.assertTrue(receipt["legacy_tool_parser_metadata_missing"])
            other["checkpoint_identity"]["tool_parser"] = "pythonic"
            with self.assertRaisesRegex(RuntimeError, "another incompatible protocol"):
                runner.import_all(targets)
            del other["checkpoint_identity"]["tool_parser"]
            # A replica-only chunk cannot be silently thrown away or merged.
            data = result(other, 1)
            (root / "v4" / "predictions-000001.jsonl").write_bytes(data)
            (root / "v4" / "predictions-000001.provenance.json").write_bytes(canonical({"sha256": digest(data)}))
            with self.assertRaisesRegex(RuntimeError, "no completed canonical counterpart"):
                runner.import_all(targets)
            self.assertFalse((root / "control.json").exists())

    def test_all_advertised_chunks_retained_past_first32_and_original_provenance_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            spec = manifest()
            spec["checkpoint_identity"].update(model_revision=migration.common.REVISIONS[20],
                olmo3_fp32_rmsnorm_compatibility_patch="easydel-0.3-olmo3-rmsnorm-fp32-20260818-v1")
            generation = migration.common.checkpoint_manifest(spec, 20)
            target = dict(step=20, kind="canonical", run=dict(claim_token="current", run_id="current", tpu_name="tpu", zone="us-east5-b"))
            runner = object.__new__(migration.Migration)
            runner.db = SimpleNamespace(root=root)
            cache = root / generation
            runner.cache = lambda *args: cache
            batches = []
            def export(*args, **kwargs):
                batches.append(kwargs["numbers"])
                return {str(number): base64.b64encode(result(spec, number)).decode() for number in kwargs["numbers"]}
            runner.canonical = SimpleNamespace(call=export)
            observation = dict(manifest=spec, generation=generation, available=list(range(70)))
            with patch.object(migration.shutil, "disk_usage", return_value=SimpleNamespace(free=10 * 1024 ** 3)):
                retained = runner.retain_all(target, observation)
            self.assertEqual(retained["retained"], 560)
            self.assertEqual(list(map(len, batches)), [32, 32, 6])
            # Simulate a retained earlier claim: preserve its per-chunk receipt,
            # not the current migration run's identity, in the logical ledger.
            original = {"run_id": "older-producer", "sha256": digest(result(spec, 0))}
            (cache / "predictions-000000.provenance.json").write_bytes(canonical(original))
            ledger = SharedChunks(root / "ledger")
            ledger.add_experiment("exp", spec)
            ledger.import_directory("exp", cache, {"migration_current_run": "current"})
            with ledger._connect() as conn:
                provenance = json.loads(conn.execute("SELECT provenance FROM chunks WHERE number=0").fetchone()[0])
            self.assertEqual(provenance["original_provenance"], original)


if __name__ == "__main__":
    unittest.main()
