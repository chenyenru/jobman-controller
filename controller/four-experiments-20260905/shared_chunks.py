"""Durable unfinished-only inference ledger; no cloud storage or timed lease stealing.

Only the controller registers/fences workers. Broker credentials authorize one
worker, and completion is acknowledged only after its immutable result is fsynced.
Imported legacy predictions retain their original producer manifest and sampling
schedule. New predictions use shared-chunk-seed-v1, not the legacy RNG stream.
"""
from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import time

MAX_CHUNK_BYTES = 16 * 1024 * 1024
EXECUTION_ONLY = frozenset({"axis_dims", "model", "generation_shard_count"})
IDENTITY_FIELDS = frozenset({"resource_id", "tpu_name", "zone", "worker_index",
                             "boot_id", "pid_start_ticks", "external_run_id"})
SCHEDULE = "shared-chunk-seed-v1"


class LedgerError(ValueError):
    pass


class Conflict(LedgerError):
    pass


class Unauthorized(LedgerError):
    pass


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def chunk_seed(experiment_id, model_revision, logical_hash, number):
    return int.from_bytes(hashlib.sha256(canonical(
        [SCHEDULE, 0, experiment_id, model_revision, logical_hash, number])).digest()[:4], "big")


def validate_manifest(manifest):
    try:
        identity = manifest["checkpoint_identity"]
        hashes, chunks = manifest["request_sha256"], manifest["chunks"]
        flat = [index for chunk in chunks for index in chunk]
        valid = (type(manifest.get("version")) is int and manifest["version"] == 2
                 and type(manifest.get("request_count")) is int
                 and manifest["request_count"] == 3840
                 and isinstance(identity, dict)
                 and re.fullmatch(r"[0-9a-f]{40}", identity["model_revision"])
                 and type(identity.get("generation_seed")) is int
                 and identity["generation_seed"] == 0
                 and len(hashes) == 3840 and len(chunks) == 480
                 and all(isinstance(h, str) and re.fullmatch(r"[0-9a-f]{64}", h) for h in hashes)
                 and all(isinstance(chunk, list) and len(chunk) == 8 for chunk in chunks)
                 and all(type(index) is int for index in flat)
                 and sorted(flat) == list(range(3840)))
        if not valid:
            raise LedgerError("invalid immutable request manifest")
        canonical(manifest)
    except (KeyError, TypeError, ValueError) as exc:
        raise LedgerError("invalid immutable request manifest") from exc
    return manifest


def logical_manifest(manifest):
    validate_manifest(manifest)
    normalized = json.loads(canonical(manifest))
    identity = normalized["checkpoint_identity"]
    # Only explicit execution-local fields are ignored. No protocol settings,
    # model revisions, request ordering or chunk boundaries are normalized away.
    model = identity.get("model")
    if model is not None and (not isinstance(model, str) or not model.startswith("/")):
        raise LedgerError("only an absolute local model path may be normalized")
    for key in EXECUTION_ONLY:
        identity.pop(key, None)
    return normalized


def validate_chunk(data, manifest, number):
    if type(number) is not int or not 0 <= number < 480:
        raise LedgerError("invalid chunk number")
    if not isinstance(data, bytes) or not data or len(data) > MAX_CHUNK_BYTES:
        raise LedgerError("invalid result size")
    try:
        rows = [json.loads(line) for line in data.decode("utf-8").splitlines()]
        indices = [row["index"] for row in rows]
        if (len(rows) != 8 or any(type(i) is not int for i in indices)
                or sorted(indices) != sorted(manifest["chunks"][number])
                or any(row["request_sha256"] != manifest["request_sha256"][row["index"]]
                       or not isinstance(row["response"], dict) for row in rows)):
            raise LedgerError("chunk request identity/count mismatch")
        canonical(rows)
    except (UnicodeError, KeyError, IndexError, TypeError, ValueError) as exc:
        raise LedgerError("chunk request identity/count mismatch") from exc
    return rows


def _local(path):
    path = Path(path).absolute().resolve()
    # Reject object-backed mounts before mkdir, traversal, or writes.
    for line in Path("/proc/mounts").read_text().splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        mount = Path(parts[1].replace("\\040", " "))
        if (path == mount or mount in path.parents) and (
                "fuse" in parts[2] or parts[2] in {"nfs", "nfs4", "cifs"}):
            raise LedgerError("ledger requires local durable filesystem")
    return path


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _mkdir(path):
    missing = []
    current = path
    while not current.exists():
        missing.append(current)
        current = current.parent
    for directory in reversed(missing):
        directory.mkdir(mode=0o700, exist_ok=True)
        _fsync_dir(directory.parent)


def _contained(root, path):
    resolved = _local(path)
    if resolved != Path(path).absolute() or not resolved.is_relative_to(root):
        raise LedgerError("symlink or escaped artifact path refused")
    return resolved


def _immutable(path, data):
    """Atomically publish exact bytes once; a crash leaves at most an orphan."""
    path = _local(path)
    _mkdir(path.parent)
    if path.exists():
        if path.read_bytes() != data:
            raise Conflict("immutable artifact differs")
        return
    temporary = path.parent / (".publish-" + secrets.token_hex(16))
    try:
        with temporary.open("xb") as stream:
            os.chmod(temporary, 0o600)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise Conflict("immutable artifact differs")
        _fsync_dir(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


class SharedChunks:
    def __init__(self, root, *, check_integrity=True):
        self.root = _local(root)
        _mkdir(self.root)
        self.database = self.root / "shared-chunks.sqlite3"
        with contextlib.closing(self._connect()) as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS experiments (
                    id TEXT PRIMARY KEY, manifest TEXT NOT NULL,
                    logical_hash TEXT NOT NULL, created REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS workers (
                    id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL REFERENCES experiments(id),
                    identity TEXT NOT NULL, token_hash TEXT NOT NULL, state TEXT NOT NULL,
                    created REAL NOT NULL, heartbeat REAL NOT NULL, fence_evidence TEXT);
                CREATE UNIQUE INDEX IF NOT EXISTS active_identity ON workers(identity)
                    WHERE state='ACTIVE';
                CREATE TABLE IF NOT EXISTS chunks (
                    experiment_id TEXT NOT NULL REFERENCES experiments(id), number INTEGER NOT NULL,
                    state TEXT NOT NULL, worker_id TEXT REFERENCES workers(id), claim_token TEXT,
                    result_path TEXT, result_hash TEXT, provenance TEXT, claimed REAL, completed REAL,
                    PRIMARY KEY (experiment_id,number));
                CREATE UNIQUE INDEX IF NOT EXISTS one_chunk_per_worker ON chunks(worker_id)
                    WHERE state='CLAIMED';
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY, at REAL NOT NULL, experiment_id TEXT,
                    kind TEXT NOT NULL, detail TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS worker_drains (
                    worker_id TEXT PRIMARY KEY REFERENCES workers(id),
                    reason TEXT NOT NULL, requested REAL NOT NULL);
            """)
        os.chmod(self.database, 0o600)
        if check_integrity:
            self.check_integrity()

    def _connect(self):
        conn = sqlite3.connect(self.database, timeout=30, isolation_level=None)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA synchronous=FULL")
        except BaseException:
            conn.close()
            raise
        return conn

    @contextlib.contextmanager
    def _transaction(self):
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _event(conn, experiment, kind, detail):
        conn.execute("INSERT INTO events(at,experiment_id,kind,detail) VALUES(?,?,?,?)",
                     (time.time(), experiment, kind, canonical(detail).decode()))

    @staticmethod
    def _experiment(conn, experiment_id):
        row = conn.execute("SELECT * FROM experiments WHERE id=?", (experiment_id,)).fetchone()
        if row is None:
            raise LedgerError("unknown experiment")
        return row, json.loads(row["manifest"])

    @staticmethod
    def _worker(conn, worker_id):
        row = conn.execute("SELECT * FROM workers WHERE id=?", (worker_id,)).fetchone()
        if row is None or row["state"] != "ACTIVE":
            raise Unauthorized("inactive or unknown worker")
        return row

    def add_experiment(self, experiment_id, manifest):
        if not isinstance(experiment_id, str) or not re.fullmatch(r"[a-zA-Z0-9._-]{1,200}", experiment_id):
            raise LedgerError("invalid experiment id")
        normalized_hash = digest(canonical(logical_manifest(manifest)))
        with self._transaction() as conn:
            row = conn.execute("SELECT * FROM experiments WHERE id=?", (experiment_id,)).fetchone()
            if row:
                if row["logical_hash"] != normalized_hash:
                    raise Conflict("experiment immutable manifest changed")
                return row["logical_hash"]
            conn.execute("INSERT INTO experiments VALUES(?,?,?,?)", (
                experiment_id, canonical(manifest).decode(), normalized_hash, time.time()))
            conn.executemany("INSERT INTO chunks(experiment_id,number,state) VALUES(?,?,'PENDING')",
                             [(experiment_id, number) for number in range(480)])
            self._event(conn, experiment_id, "created", {"logical_manifest_sha256": normalized_hash})
        return normalized_hash

    def register_worker(self, experiment_id, identity):
        if not isinstance(identity, dict) or not IDENTITY_FIELDS.issubset(identity):
            raise LedgerError("incomplete process/TPU identity")
        if (type(identity["worker_index"]) is not int or identity["worker_index"] < 0
                or any(not isinstance(identity[key], str) or not identity[key]
                       for key in IDENTITY_FIELDS - {"worker_index"})):
            raise LedgerError("invalid process/TPU identity")
        encoded = canonical(identity).decode()
        worker_id, token = secrets.token_hex(16), secrets.token_urlsafe(32)
        with self._transaction() as conn:
            self._experiment(conn, experiment_id)
            # Same resource cannot get a second active claim under a different PID
            # or experiment until the controller explicitly fences its old owner.
            for row in conn.execute("SELECT identity FROM workers WHERE state='ACTIVE'"):
                other = json.loads(row["identity"])
                if (other["resource_id"], other["worker_index"]) == (identity["resource_id"], identity["worker_index"]):
                    raise Conflict("resource already has active worker")
            conn.execute("INSERT INTO workers VALUES(?,?,?,?, 'ACTIVE',?,?,NULL)", (
                worker_id, experiment_id, encoded, digest(token.encode()), time.time(), time.time()))
            self._event(conn, experiment_id, "worker_registered", {"worker_id": worker_id, "identity": identity})
        return {"worker_id": worker_id, "bearer_token": token}

    def authenticate(self, worker_id, token):
        if not isinstance(token, str) or not 20 <= len(token) <= 200:
            raise Unauthorized("invalid worker credentials")
        with contextlib.closing(self._connect()) as conn:
            worker = self._worker(conn, worker_id)
            if not hmac.compare_digest(worker["token_hash"], digest(token.encode())):
                raise Unauthorized("invalid worker credentials")

    def request_drain(self, worker_id, *, expected_identity, reason):
        """Finish the owned chunk durably, then refuse further work.

        This never fences a process or releases an in-flight chunk. The normal
        fresh process-absence barrier remains required after cooperative exit.
        """
        if not isinstance(reason, str) or not reason.strip():
            raise LedgerError('drain requires a reason')
        with self._transaction() as conn:
            worker = self._worker(conn, worker_id)
            if json.loads(worker['identity']) != expected_identity:
                raise Conflict('drain worker identity changed')
            conn.execute('INSERT OR IGNORE INTO worker_drains VALUES(?,?,?)',
                         (worker_id, reason, time.time()))
            self._event(conn, worker['experiment_id'], 'drain_requested',
                        {'worker_id': worker_id, 'reason': reason})

    def claim(self, worker_id, producer_manifest=None):
        with self._transaction() as conn:
            worker = self._worker(conn, worker_id)
            experiment = worker["experiment_id"]
            exp, manifest = self._experiment(conn, experiment)
            if producer_manifest is not None and digest(canonical(logical_manifest(producer_manifest))) != exp["logical_hash"]:
                raise Conflict("producer protocol manifest mismatch")
            chunk = conn.execute("SELECT * FROM chunks WHERE worker_id=? AND state='CLAIMED'", (worker_id,)).fetchone()
            if chunk is None:
                if conn.execute('SELECT 1 FROM worker_drains WHERE worker_id=?', (worker_id,)).fetchone():
                    return {'status': 'drained', 'worker_id': worker_id}
                chunk = conn.execute("SELECT * FROM chunks WHERE experiment_id=? AND state='PENDING' ORDER BY number LIMIT 1", (experiment,)).fetchone()
                if chunk is None:
                    unfinished = conn.execute("SELECT count(*) FROM chunks WHERE experiment_id=? AND state!='DONE'", (experiment,)).fetchone()[0]
                    return {"status": "wait" if unfinished else "done"}
                token = secrets.token_urlsafe(32)
                conn.execute("UPDATE chunks SET state='CLAIMED',worker_id=?,claim_token=?,claimed=? WHERE experiment_id=? AND number=?", (worker_id, token, time.time(), experiment, chunk["number"]))
                chunk = conn.execute("SELECT * FROM chunks WHERE experiment_id=? AND number=?", (experiment, chunk["number"])).fetchone()
                self._event(conn, experiment, "claimed", {"worker_id": worker_id, "chunk_number": chunk["number"]})
            conn.execute("UPDATE workers SET heartbeat=? WHERE id=?", (time.time(), worker_id))
            number = chunk["number"]
            indices = manifest["chunks"][number]
            return {"status": "claimed", "experiment_id": experiment, "chunk_number": number,
                    "claim_token": chunk["claim_token"], "indices": indices,
                    "request_hashes": [manifest["request_sha256"][index] for index in indices],
                    "chunk_seed": chunk_seed(experiment, manifest["checkpoint_identity"]["model_revision"], exp["logical_hash"], number),
                    "sampling_schedule": SCHEDULE, "logical_manifest_sha256": exp["logical_hash"]}

    def _retain(self, experiment, number, data, provenance):
        checksum = digest(data)
        # Separate receipts allow an orphaned pre-commit producer to coexist
        # with a fenced replacement producing exactly the same output bytes.
        receipt = digest(canonical(provenance))
        relative = f"artifacts/{experiment}/{number:06d}/{checksum}-{receipt}.jsonl"
        _immutable(self.root / relative, data)
        _immutable(self.root / (relative + ".provenance.json"), canonical(provenance))
        return relative, checksum

    def _producer_manifest(self, manifest):
        data = canonical(manifest)
        checksum = digest(data)
        relative = f"producer-manifests/{checksum}.json"
        _immutable(self.root / relative, data)
        return {"producer_manifest_sha256": checksum, "producer_manifest_path": relative}

    def complete(self, worker_id, claim_token, chunk_number, data, producer_manifest, producer_identity):
        with self._transaction() as conn:
            worker = self._worker(conn, worker_id)
            experiment = worker["experiment_id"]
            exp, manifest = self._experiment(conn, experiment)
            if canonical(producer_identity).decode() != worker["identity"]:
                raise Unauthorized("producer process identity mismatch")
            if digest(canonical(logical_manifest(producer_manifest))) != exp["logical_hash"]:
                raise Conflict("producer protocol manifest mismatch")
            validate_chunk(data, manifest, chunk_number)
            chunk = conn.execute("SELECT * FROM chunks WHERE experiment_id=? AND number=?", (experiment, chunk_number)).fetchone()
            if (chunk["worker_id"] != worker_id or not isinstance(claim_token, str)
                    or not hmac.compare_digest(chunk["claim_token"] or "", claim_token)):
                raise Conflict("stale or foreign chunk claim")
            if chunk["state"] == "DONE":
                if chunk["result_hash"] != digest(data):
                    raise Conflict("completion retry changed result bytes")
                return {"status": "completed", "durable": True, "chunk_number": chunk_number, "sha256": chunk["result_hash"], "duplicate": True}
            if chunk["state"] != "CLAIMED":
                raise Conflict("chunk is not claimed")
            provenance = {"kind": "shared-worker", "producer_identity": producer_identity,
                          **self._producer_manifest(producer_manifest), "worker_id": worker_id,
                          "sampling_schedule": SCHEDULE, "logical_manifest_sha256": exp["logical_hash"],
                          "chunk_seed": chunk_seed(experiment, manifest["checkpoint_identity"]["model_revision"], exp["logical_hash"], chunk_number),
                          "chunk_number": chunk_number, "result_sha256": digest(data)}
            relative, checksum = self._retain(experiment, chunk_number, data, provenance)
            conn.execute("UPDATE chunks SET state='DONE',result_path=?,result_hash=?,provenance=?,completed=? WHERE experiment_id=? AND number=?", (relative, checksum, canonical(provenance).decode(), time.time(), experiment, chunk_number))
            self._event(conn, experiment, "completed", {"worker_id": worker_id, "chunk_number": chunk_number, "sha256": checksum})
        return {"status": "completed", "durable": True, "chunk_number": chunk_number, "sha256": checksum, "duplicate": False}

    def heartbeat(self, worker_id):
        with self._transaction() as conn:
            self._worker(conn, worker_id)
            conn.execute("UPDATE workers SET heartbeat=? WHERE id=?", (time.time(), worker_id))
        return {"status": "ok"}

    def fence_worker(self, worker_id, evidence):
        with self._transaction() as conn:
            worker = self._worker(conn, worker_id)
            if (not isinstance(evidence, dict) or evidence.get("proven_absence") is not True
                    or canonical(evidence.get("identity")).decode() != worker["identity"]
                    or not isinstance(evidence.get("reason"), str) or not evidence["reason"].strip()):
                raise LedgerError("fencing requires affirmative exact-process absence evidence")
            conn.execute("UPDATE workers SET state='FENCED',token_hash='',fence_evidence=? WHERE id=?", (canonical(evidence).decode(), worker_id))
            count = conn.execute("UPDATE chunks SET state='PENDING',worker_id=NULL,claim_token=NULL,claimed=NULL WHERE worker_id=? AND state='CLAIMED'", (worker_id,)).rowcount
            self._event(conn, worker["experiment_id"], "worker_fenced", {"worker_id": worker_id, "evidence": evidence, "released_chunks": count})
        return {"released_chunks": count}

    def import_directory(self, experiment_id, directory, provenance):
        """Call canonical first, then replicas. Read 480 exact files, never list."""
        directory = _local(directory)
        producer = json.loads(_contained(directory, directory / "manifest.json").read_bytes())
        imported = duplicate = 0
        with self._transaction() as conn:
            exp, manifest = self._experiment(conn, experiment_id)
            if digest(canonical(logical_manifest(producer))) != exp["logical_hash"]:
                raise Conflict("import producer protocol manifest mismatch")
            producer_reference = self._producer_manifest(producer)
            # First validate every existing file: a corrupt later file must not
            # result in a partially imported transaction.
            validated = []
            for number in range(480):
                path = _contained(directory, directory / f"predictions-{number:06d}.jsonl")
                if not path.exists():
                    continue
                if path.stat().st_size > MAX_CHUNK_BYTES:
                    raise LedgerError("oversize import chunk")
                data = path.read_bytes()
                validate_chunk(data, manifest, number)
                validated.append((number, path, digest(data)))
            for number, path, expected_hash in validated:
                chunk = conn.execute("SELECT * FROM chunks WHERE experiment_id=? AND number=?", (experiment_id, number)).fetchone()
                if chunk["state"] == "DONE":
                    duplicate += 1
                    continue
                if chunk["state"] != "PENDING":
                    raise Conflict("cannot import over an active claim")
                data = _contained(directory, path).read_bytes()
                if digest(data) != expected_hash:
                    raise Conflict("source changed during import")
                original_provenance = None
                original_path = _contained(directory, path.with_suffix(".provenance.json"))
                if original_path.exists():
                    if original_path.stat().st_size > 1024 * 1024:
                        raise LedgerError("oversize original chunk provenance")
                    original_provenance = json.loads(original_path.read_bytes())
                    if (not isinstance(original_provenance, dict)
                            or original_provenance.get("sha256") != expected_hash):
                        raise LedgerError("original producer provenance checksum mismatch")
                detail = {"kind": "legacy-import", "source": str(directory), "source_provenance": provenance,
                          **producer_reference, "sampling_schedule": "legacy-sequential-seed-0",
                          "logical_manifest_sha256": exp["logical_hash"], "chunk_number": number,
                          "result_sha256": digest(data)}
                if original_provenance is not None:
                    detail["original_provenance"] = original_provenance
                relative, checksum = self._retain(experiment_id, number, data, detail)
                conn.execute("UPDATE chunks SET state='DONE',result_path=?,result_hash=?,provenance=?,completed=? WHERE experiment_id=? AND number=?", (relative, checksum, canonical(detail).decode(), time.time(), experiment_id, number))
                imported += 1
            self._event(conn, experiment_id, "imported", {"source": str(directory), "imported": imported, "duplicates": duplicate, "provenance": provenance})
        return {"imported": imported, "duplicates": duplicate}

    def status(self, experiment_id):
        with contextlib.closing(self._connect()) as conn:
            exp, _ = self._experiment(conn, experiment_id)
            counts = {row[0]: row[1] for row in conn.execute("SELECT state,count(*) FROM chunks WHERE experiment_id=? GROUP BY state", (experiment_id,))}
            workers = [{"worker_id": row["id"], "identity": json.loads(row["identity"]), "state": row["state"], "heartbeat": row["heartbeat"]} for row in conn.execute("SELECT * FROM workers WHERE experiment_id=?", (experiment_id,))]
            chunks = [{"chunk_number": row["number"], "state": row["state"], "worker_id": row["worker_id"], "result_sha256": row["result_hash"]} for row in conn.execute("SELECT * FROM chunks WHERE experiment_id=? ORDER BY number", (experiment_id,))]
        return {"experiment_id": experiment_id, "logical_manifest_sha256": exp["logical_hash"],
                "completed": counts.get("DONE", 0) * 8, "total": 3840,
                "done_chunks": counts.get("DONE", 0), "claimed_chunks": counts.get("CLAIMED", 0),
                "pending_chunks": counts.get("PENDING", 0), "workers": workers, "chunks": chunks}

    def worker_rows(self, experiment_id=None):
        with contextlib.closing(self._connect()) as conn:
            query = "SELECT * FROM workers"
            params = ()
            if experiment_id is not None:
                query += " WHERE experiment_id=?"
                params = (experiment_id,)
            results = []
            for row in conn.execute(query, params):
                claim = conn.execute("SELECT number,claimed FROM chunks WHERE worker_id=? AND state='CLAIMED'", (row["id"],)).fetchone()
                completed = conn.execute("SELECT count(*) FROM chunks WHERE worker_id=? AND state='DONE'", (row["id"],)).fetchone()[0]
                results.append({"worker_id": row["id"], "experiment_id": row["experiment_id"],
                                "identity": json.loads(row["identity"]), "state": row["state"],
                                "created": row["created"], "heartbeat": row["heartbeat"],
                                "current_claim": dict(claim) if claim else None,
                                "completed_chunks": completed, "completed": completed * 8,
                                "fence_evidence": json.loads(row["fence_evidence"]) if row["fence_evidence"] else None})
            return results

    def worker(self, worker_id):
        for worker in self.worker_rows():
            if worker["worker_id"] == worker_id:
                return worker
        raise LedgerError("unknown worker")

    def check_integrity(self):
        """Audit one consistent metadata snapshot without locking during disk I/O.

        DONE artifacts and their references are immutable. A concurrent claim,
        completion or fence therefore cannot invalidate this captured snapshot;
        newly completed artifacts are checked by complete() before publication.
        Worker ownership must be validated against the same snapshot, not a
        later live worker state after a legitimate concurrent fence.
        """
        with contextlib.closing(self._connect()) as conn:
            conn.execute("BEGIN")
            if [row[0] for row in conn.execute("PRAGMA integrity_check").fetchall()] != ["ok"]:
                raise LedgerError("SQLite integrity check failed")
            if conn.execute("PRAGMA foreign_key_check").fetchall():
                raise LedgerError("ledger foreign-key integrity check failed")
            experiments = [dict(row) for row in conn.execute("SELECT * FROM experiments").fetchall()]
            chunks = [dict(row) for row in conn.execute("SELECT * FROM chunks ORDER BY experiment_id,number").fetchall()]
            workers = {row["id"]: dict(row) for row in conn.execute("SELECT id,experiment_id,state FROM workers").fetchall()}
            conn.commit()
        # No SQLite connection or cursor survives into artifact validation.
        by_experiment = {exp["id"]: [] for exp in experiments}
        for chunk in chunks:
            by_experiment[chunk["experiment_id"]].append(chunk)
        for exp in experiments:
            manifest = json.loads(exp["manifest"])
            if digest(canonical(logical_manifest(manifest))) != exp["logical_hash"]:
                raise LedgerError("ledger manifest corruption")
            experiment_chunks = by_experiment[exp["id"]]
            if [row["number"] for row in experiment_chunks] != list(range(480)):
                raise LedgerError("ledger chunk index corruption")
            for chunk in experiment_chunks:
                if chunk["state"] == "DONE":
                    detail = json.loads(chunk["provenance"])
                    receipt = digest(canonical(detail))
                    path = _contained(self.root, self.root / chunk["result_path"])
                    expected = f'artifacts/{exp["id"]}/{chunk["number"]:06d}/{chunk["result_hash"]}-{receipt}.jsonl'
                    if chunk["result_path"] != expected:
                        raise LedgerError("ledger result path corruption")
                    try:
                        data = path.read_bytes()
                        stored = _contained(self.root, self.root / (chunk["result_path"] + ".provenance.json")).read_bytes()
                        producer_bytes = _contained(self.root, self.root / detail["producer_manifest_path"]).read_bytes()
                    except OSError as exc:
                        raise LedgerError("durable result missing") from exc
                    if digest(data) != chunk["result_hash"] or stored != chunk["provenance"].encode():
                        raise LedgerError("durable result checksum/provenance corruption")
                    if (digest(producer_bytes) != detail["producer_manifest_sha256"]
                            or digest(canonical(logical_manifest(json.loads(producer_bytes)))) != exp["logical_hash"]):
                        raise LedgerError("durable producer manifest corruption")
                    validate_chunk(data, manifest, chunk["number"])
                elif chunk["state"] == "CLAIMED":
                    owner = workers.get(chunk["worker_id"])
                    if not owner or owner["state"] != "ACTIVE" or owner["experiment_id"] != exp["id"]:
                        raise LedgerError("claimed chunk has no matching active snapshot owner")
                    if not chunk["claim_token"]:
                        raise LedgerError("claim has no fencing token")
                elif chunk["state"] != "PENDING":
                    raise LedgerError("unknown chunk state")

    def finalize(self, experiment_id, destination):
        """Materialize a derived canonical-shaped input, never edit producers.

        This performs no generation. The provenance index explicitly labels the
        mixed legacy/distributed schedule and points to every original manifest.
        """
        destination = _local(destination)
        self.check_integrity()
        with self._transaction() as conn:
            exp, manifest = self._experiment(conn, experiment_id)
            chunks = conn.execute("SELECT * FROM chunks WHERE experiment_id=? ORDER BY number", (experiment_id,)).fetchall()
            if any(chunk["state"] != "DONE" for chunk in chunks):
                raise Conflict("cannot finalize unfinished experiment")
            producer_index = []
            for chunk in chunks:
                data = _contained(self.root, self.root / chunk["result_path"]).read_bytes()
                if digest(data) != chunk["result_hash"]:
                    raise LedgerError("result changed during finalization")
                _immutable(destination / f'predictions-{chunk["number"]:06d}.jsonl', data)
                provenance = json.loads(chunk["provenance"])
                producer_bytes = _contained(self.root, self.root / provenance["producer_manifest_path"]).read_bytes()
                _immutable(destination / provenance["producer_manifest_path"], producer_bytes)
                producer_index.append(provenance)
            _immutable(destination / "manifest.json", canonical(manifest))
            merged = {"kind": "derived-shared-chunk-assembly", "experiment_id": experiment_id,
                      "logical_manifest_sha256": exp["logical_hash"],
                      "sampling_schedule": "legacy-sequential-seed-0 + " + SCHEDULE,
                      "canonical_manifest_is_compatibility_view_not_producer_identity": True,
                      "chunks": producer_index}
            _immutable(destination / "shared-provenance.json", canonical(merged))
            _immutable(destination / "COMPLETE.json", canonical({"experiment_id": experiment_id,
                       "provenance_sha256": digest(canonical(merged)), "completed": 3840}))
        return {"status": "done", "directory": str(destination), "completed": 3840}
