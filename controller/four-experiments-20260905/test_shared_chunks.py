"""Safety checks for deduplication, fencing, durability and remote authentication."""
import base64
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

from shared_chunks import SharedChunks, Conflict, LedgerError, Unauthorized, canonical
from shared_chunk_broker import make_server


def manifest():
    return {"version": 2, "request_count": 3840,
            "request_sha256": [hashlib.sha256(str(i).encode()).hexdigest() for i in range(3840)],
            "chunks": [list(range(i, i + 8)) for i in range(0, 3840, 8)],
            "checkpoint_identity": {"model_revision": "a" * 40, "generation_seed": 0,
                                    "model": "/models/local", "axis_dims": [8, 1],
                                    "generation_shard_count": 1, "temperature": 1}}


def identity(number=0):
    return {"resource_id": "resource", "tpu_name": "tpu", "zone": "us-east5-b",
            "worker_index": number, "boot_id": "boot", "pid_start_ticks": str(100 + number),
            "external_run_id": "run"}


def result(spec, number, text="answer"):
    return b"".join(canonical({"index": i, "request_sha256": spec["request_sha256"][i],
                               "response": {"text": text}}) + b"\n" for i in spec["chunks"][number])


class SharedLedgerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.spec = manifest()
        self.ledger = SharedChunks(self.root / "ledger")
        self.ledger.add_experiment("exp", self.spec)

    def register(self, number=0):
        return self.ledger.register_worker("exp", identity(number))["worker_id"]

    def test_drain_preserves_inflight_until_durable_completion(self):
        worker = self.register()
        claim = self.ledger.claim(worker)
        self.ledger.request_drain(worker, expected_identity=identity(), reason='training recovery')
        self.assertEqual(self.ledger.claim(worker)['claim_token'], claim['claim_token'])
        self.ledger.complete(worker, claim['claim_token'], 0, result(self.spec, 0), self.spec, identity())
        self.assertEqual(self.ledger.claim(worker)['status'], 'drained')
        self.assertEqual(self.ledger.status('exp')['done_chunks'], 1)
        self.assertEqual(self.ledger.status('exp')['claimed_chunks'], 0)
        # Drain intent survives a controller restart.
        self.assertEqual(SharedChunks(self.root/'ledger').claim(worker)['status'], 'drained')

    def test_drain_rejects_changed_identity(self):
        worker = self.register()
        with self.assertRaises(Conflict):
            self.ledger.request_drain(worker, expected_identity=identity(7), reason='training recovery')
        self.assertEqual(self.ledger.claim(worker)['status'], 'claimed')

    def test_atomic_concurrent_claims_and_one_inflight_per_worker(self):
        workers = [self.register(i) for i in range(16)]
        with ThreadPoolExecutor(max_workers=16) as pool:
            claims = list(pool.map(self.ledger.claim, workers))
        self.assertEqual(len({claim["chunk_number"] for claim in claims}), 16)
        with ThreadPoolExecutor(max_workers=16) as pool:
            repeated = list(pool.map(self.ledger.claim, [workers[0]] * 16))
        self.assertEqual({claim["claim_token"] for claim in repeated}, {claims[0]["claim_token"]})
        self.assertEqual(self.ledger.status("exp")["claimed_chunks"], 16)

    def test_expired_heartbeat_cannot_steal_claim_fence_rejects_late_completion(self):
        worker = self.register()
        claim = self.ledger.claim(worker)
        with self.ledger._transaction() as conn:
            conn.execute("UPDATE workers SET heartbeat=0")
            conn.execute("UPDATE chunks SET claimed=0 WHERE state='CLAIMED'")
        another = self.register(1)
        self.assertNotEqual(self.ledger.claim(another)["chunk_number"], claim["chunk_number"])
        with self.assertRaises(LedgerError):
            self.ledger.fence_worker(worker, {"proven_absence": False, "identity": identity(), "reason": "expired"})
        with self.assertRaises(LedgerError):
            self.ledger.fence_worker(worker, {"proven_absence": True, "identity": identity(3), "reason": "wrong process"})
        self.ledger.fence_worker(worker, {"proven_absence": True, "identity": identity(), "reason": "two successful process absence observations"})
        replacement = self.register()
        replacement_claim = self.ledger.claim(replacement)
        self.assertEqual(replacement_claim["chunk_number"], claim["chunk_number"])
        self.assertNotEqual(replacement_claim["claim_token"], claim["claim_token"])
        with self.assertRaises(Unauthorized):
            self.ledger.complete(worker, claim["claim_token"], 0, result(self.spec, 0), self.spec, identity())

    def test_completion_durable_ack_and_exact_retry(self):
        worker = self.register()
        claim = self.ledger.claim(worker)
        args = (worker, claim["claim_token"], 0, result(self.spec, 0), self.spec, identity())
        with patch("shared_chunks._immutable", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.ledger.complete(*args)
        self.assertEqual(self.ledger.status("exp")["done_chunks"], 0)
        self.assertEqual(self.ledger.claim(worker)["claim_token"], claim["claim_token"])
        ack = self.ledger.complete(*args)
        self.assertTrue(ack["durable"])
        self.assertFalse(ack["duplicate"])
        self.assertTrue(self.ledger.complete(*args)["duplicate"])
        with self.assertRaises(Conflict):
            self.ledger.complete(worker, claim["claim_token"], 0, result(self.spec, 0, "different"), self.spec, identity())
        reopened = SharedChunks(self.root / "ledger")
        self.assertEqual(reopened.status("exp")["completed"], 8)
        self.assertEqual(reopened.claim(worker)["chunk_number"], 1)

    def test_completed_file_corruption_fails_closed_on_restart(self):
        worker = self.register()
        claim = self.ledger.claim(worker)
        self.ledger.complete(worker, claim["claim_token"], 0, result(self.spec, 0), self.spec, identity())
        with self.ledger._connect() as conn:
            path = self.ledger.root / conn.execute("SELECT result_path FROM chunks WHERE state='DONE'").fetchone()[0]
        path.write_bytes(b"corrupt")
        with self.assertRaises(LedgerError):
            SharedChunks(self.root / "ledger")

    def test_slow_integrity_artifact_read_does_not_block_claim_complete_or_fence(self):
        first, old_owner, new_owner = self.register(), self.register(1), self.register(2)
        first_claim = self.ledger.claim(first)
        self.ledger.complete(first, first_claim["claim_token"], 0, result(self.spec, 0), self.spec, identity())
        self.assertEqual(self.ledger.claim(old_owner)["chunk_number"], 1)
        with self.ledger._connect() as conn:
            artifact = self.ledger.root / conn.execute("SELECT result_path FROM chunks WHERE number=0").fetchone()[0]
            self.assertEqual(conn.execute("PRAGMA synchronous").fetchone()[0], 2)
        verifying, release = threading.Event(), threading.Event()
        original_read = Path.read_bytes

        def slow_read(path):
            if path == artifact:
                verifying.set()
                if not release.wait(10):
                    raise TimeoutError("test artifact verification was not released")
            return original_read(path)

        def writer():
            claimed = self.ledger.claim(new_owner)
            self.assertEqual(claimed["chunk_number"], 2)
            self.ledger.complete(new_owner, claimed["claim_token"], 2, result(self.spec, 2), self.spec, identity(2))
            self.ledger.fence_worker(old_owner, {"proven_absence": True, "identity": identity(1),
                                               "reason": "independently verified process absence"})
            return claimed

        with patch.object(Path, "read_bytes", slow_read), ThreadPoolExecutor(max_workers=2) as pool:
            audit = pool.submit(self.ledger.check_integrity)
            try:
                self.assertTrue(verifying.wait(3), "audit never reached immutable file verification")
                # This must commit WHILE verification remains blocked. The old
                # open SELECT cursor held a shared lock and timed this out.
                self.assertEqual(pool.submit(writer).result(timeout=3)["chunk_number"], 2)
                self.assertFalse(audit.done())
            finally:
                release.set()
            # The captured CLAIMED owner was ACTIVE at snapshot time. Looking
            # up its now-FENCED live state here would be a false corruption alarm.
            audit.result(timeout=3)
        self.assertEqual(self.ledger.status("exp")["done_chunks"], 2)
        self.assertEqual(self.ledger.claim(first)["chunk_number"], 1)

    def test_crash_after_durable_files_then_fence_same_bytes_new_producer(self):
        worker = self.register()
        claim = self.ledger.claim(worker)
        args = (worker, claim["claim_token"], 0, result(self.spec, 0), self.spec, identity())
        event = self.ledger._event

        def fail_after_files(conn, experiment, kind, detail):
            if kind == "completed":
                raise OSError("simulated crash before SQLite commit")
            event(conn, experiment, kind, detail)

        with patch.object(self.ledger, "_event", side_effect=fail_after_files):
            with self.assertRaises(OSError):
                self.ledger.complete(*args)
        self.assertEqual(SharedChunks(self.ledger.root).status("exp")["done_chunks"], 0)
        self.ledger.fence_worker(worker, {"proven_absence": True, "identity": identity(), "reason": "old process confirmed gone"})
        replacement = self.register()
        replacement_claim = self.ledger.claim(replacement)
        ack = self.ledger.complete(replacement, replacement_claim["claim_token"], 0, result(self.spec, 0), self.spec, identity())
        self.assertTrue(ack["durable"])
        self.assertEqual(SharedChunks(self.ledger.root).status("exp")["done_chunks"], 1)

    def test_import_symlink_escape_is_rejected(self):
        source = self.root / "source"
        source.mkdir()
        (source / "manifest.json").write_bytes(canonical(self.spec))
        outside = self.root / "outside.jsonl"
        outside.write_bytes(result(self.spec, 0))
        (source / "predictions-000000.jsonl").symlink_to(outside)
        with self.assertRaises(LedgerError):
            self.ledger.import_directory("exp", source, {})
        self.assertEqual(self.ledger.status("exp")["done_chunks"], 0)

    def test_only_allowlisted_execution_fields_normalized(self):
        replica = copy.deepcopy(self.spec)
        replica["checkpoint_identity"].update(axis_dims=[4, 1], model="/replica/model", generation_shard_count=8)
        self.ledger.add_experiment("exp", replica)
        worker = self.register()
        self.ledger.claim(worker, replica)
        for field, value in [("model_revision", "b" * 40), ("temperature", 0.5), ("generation_seed", 2)]:
            different = copy.deepcopy(replica)
            different["checkpoint_identity"][field] = value
            with self.assertRaises(LedgerError):
                self.ledger.claim(worker, different)
        different = copy.deepcopy(replica)
        different["request_sha256"][0] = "f" * 64
        with self.assertRaises(Conflict):
            self.ledger.claim(worker, different)
        different = copy.deepcopy(replica)
        different["chunks"][0], different["chunks"][1] = different["chunks"][1], different["chunks"][0]
        with self.assertRaises(Conflict):
            self.ledger.claim(worker, different)

    def test_import_canonical_first_dedup_and_corrupt_import_rollback(self):
        canonical_source = self.root / "canonical"
        canonical_source.mkdir()
        (canonical_source / "manifest.json").write_bytes(canonical(self.spec))
        (canonical_source / "predictions-000000.jsonl").write_bytes(result(self.spec, 0, "canonical"))
        self.assertEqual(self.ledger.import_directory("exp", canonical_source, {"kind": "canonical"})["imported"], 1)
        replica = self.root / "replica"
        replica.mkdir()
        (replica / "manifest.json").write_bytes(canonical(self.spec))
        (replica / "predictions-000000.jsonl").write_bytes(result(self.spec, 0, "different replica"))
        (replica / "predictions-000001.jsonl").write_bytes(result(self.spec, 1))
        (replica / "predictions-000002.jsonl").write_bytes(b"broken")
        with self.assertRaises(LedgerError):
            self.ledger.import_directory("exp", replica, {})
        self.assertEqual(self.ledger.status("exp")["done_chunks"], 1)
        (replica / "predictions-000002.jsonl").unlink()
        self.assertEqual(self.ledger.import_directory("exp", replica, {}), {"imported": 1, "duplicates": 1})
        self.assertEqual(self.ledger.claim(self.register())["chunk_number"], 2)
        with self.ledger._connect() as conn:
            path = self.ledger.root / conn.execute("SELECT result_path FROM chunks WHERE number=0").fetchone()[0]
        self.assertEqual(path.read_bytes(), result(self.spec, 0, "canonical"))

    def test_done_distinct_from_all_inflight_and_finalizer_no_generation(self):
        source = self.root / "all"
        source.mkdir()
        (source / "manifest.json").write_bytes(canonical(self.spec))
        for number in range(479):
            (source / f"predictions-{number:06d}.jsonl").write_bytes(result(self.spec, number))
        self.ledger.import_directory("exp", source, {})
        worker, spare = self.register(), self.register(1)
        claim = self.ledger.claim(worker)
        self.assertEqual(claim["chunk_number"], 479)
        self.assertEqual(self.ledger.claim(spare), {"status": "wait"})
        with self.assertRaises(Conflict):
            self.ledger.finalize("exp", self.root / "final")
        self.ledger.complete(worker, claim["claim_token"], 479, result(self.spec, 479), self.spec, identity())
        self.assertEqual(self.ledger.claim(spare), {"status": "done"})
        self.ledger.finalize("exp", self.root / "final")
        self.assertEqual(json.loads((self.root / "final" / "COMPLETE.json").read_bytes())["completed"], 3840)
        self.assertEqual(len(json.loads((self.root / "final" / "shared-provenance.json").read_bytes())["chunks"]), 480)

    def test_http_worker_auth_and_protocol_rejection(self):
        credentials = self.ledger.register_worker("exp", identity())
        server = make_server(self.ledger, port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}/claim"

        def request(token, spec):
            return urllib.request.urlopen(urllib.request.Request(url, data=canonical({"worker_id": credentials["worker_id"], "producer_manifest": spec}), headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"}), timeout=3)

        with self.assertRaises(urllib.error.HTTPError) as wrong:
            request("x" * 43, self.spec)
        self.assertEqual(wrong.exception.code, 401)
        changed = copy.deepcopy(self.spec)
        changed["checkpoint_identity"]["temperature"] = 0.1
        with self.assertRaises(urllib.error.HTTPError) as incompatible:
            request(credentials["bearer_token"], changed)
        self.assertEqual(incompatible.exception.code, 409)
        with self.assertRaises(urllib.error.HTTPError) as missing_manifest:
            request(credentials["bearer_token"], None)
        self.assertEqual(missing_manifest.exception.code, 400)
        self.assertEqual(self.ledger.status("exp")["claimed_chunks"], 0)
        with request(credentials["bearer_token"], self.spec) as response:
            self.assertEqual(json.load(response)["status"], "claimed")
        self.ledger.fence_worker(credentials["worker_id"], {"proven_absence": True, "identity": identity(), "reason": "confirmed gone"})
        with self.assertRaises(urllib.error.HTTPError) as fenced:
            request(credentials["bearer_token"], self.spec)
        self.assertEqual(fenced.exception.code, 401)
        with self.assertRaises(ValueError):
            make_server(self.ledger, host="0.0.0.0", port=0)


if __name__ == "__main__":
    unittest.main()
