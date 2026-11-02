"""Staged read-only same-VM checkpoint identity verifier; no signals/transport.

Hash the publisher's exact tar bytes without writing a second archive. This proves
byte identity and declared full-state families, not successful deserialization or
finite Adam/model values. Run before any pause. Deadlines are cooperative between
local IO calls; the adapter must also enforce an external process timeout.
"""
from __future__ import annotations
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import tarfile
import time

FAMILIES = {'model', 'optimizer', 'total_updates', 'rollout_step'}
MAX_FILES = 50000
MAX_JSON = 16 * 1024**2
MAX_DEPTH = 64
LOCAL_FILESYSTEMS = {'ext4', 'xfs', 'btrfs'}


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_deadline(deadline):
    need(time.monotonic() < deadline, 'Checkpoint verification deadline exceeded')


def checked_local(path):
    path = Path(path)
    need(path.is_absolute() and '..' not in path.parts and path.resolve() == path,
         'Checkpoint path must be absolute without symlink ancestors')
    kind = subprocess.check_output(['findmnt', '-T', str(path), '-n', '-o', 'FSTYPE'], text=True, timeout=5).strip()
    need(kind in LOCAL_FILESYSTEMS, 'Checkpoint is not on a verified local filesystem')
    return kind


def _stat_signature(info):
    need(stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode), 'Nonregular checkpoint member')
    return dict(device=info.st_dev, inode=info.st_ino, mode=info.st_mode, uid=info.st_uid,
                gid=info.st_gid, nlink=info.st_nlink, size=info.st_size,
                mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def signature(path):
    """A single lstat, for callers' diagnostics; not a safe traversal primitive."""
    return _stat_signature(Path(path).lstat())


def mount_id(fd):
    # These exact proc files are kernel metadata, never a storage listing.
    with open(f'/proc/self/fdinfo/{fd}', 'rb') as source:
        raw = source.read(16385)
    need(len(raw) <= 16384, 'Oversized descriptor metadata')
    matches = re.findall(rb'^mnt_id:\s*(\d+)\s*$', raw, flags=re.M)
    need(len(matches) == 1, 'Cannot prove descriptor mount identity')
    return int(matches[0])


def mount_filesystem(identifier):
    with open('/proc/self/mountinfo', 'rb') as source:
        raw = source.read(4 * 1024**2 + 1)
    need(len(raw) <= 4 * 1024**2, 'Oversized mount metadata')
    matches = []
    for line in raw.splitlines():
        left, separator, right = line.partition(b' - ')
        if separator and left.split()[0] == str(identifier).encode():
            matches.append(right.split()[0].decode('ascii'))
    need(len(matches) == 1, 'Cannot prove descriptor filesystem')
    return matches[0]


def _absolute_directory(path):
    """Open each absolute component without following any symlink, including parents."""
    need(path.is_absolute() and '..' not in path.parts, 'Unsafe checkpoint path')
    flags = os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    current = os.open('/', flags)
    try:
        for part in path.parts[1:]:
            replacement = os.open(part, flags, dir_fd=current)
            os.close(current)
            current = replacement
        return current
    except BaseException:
        os.close(current)
        raise


def _read_descriptor(fd):
    # Deliberately follow this exact kernel fd link, never a checkpoint path.
    # The O_PATH descriptor has already passed the mount/type proof. This avoids
    # even a read-open on a foreign mounted file before its mount is rejected.
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK
    if stat.S_ISDIR(os.fstat(fd).st_mode):
        flags |= os.O_DIRECTORY
    return os.open(f'/proc/self/fd/{fd}', flags)


class LocalTree:
    """An anchored, no-follow tree. Reject every nested mount before scanning/reading."""
    def __init__(self, path, *, local_check=True, deadline=float('inf')):
        self.path = Path(path)
        self.deadline = deadline
        check_deadline(deadline)
        declared = checked_local(self.path) if local_check else None
        self.fd = _absolute_directory(self.path)
        try:
            self.mount = mount_id(self.fd)
            self.filesystem = mount_filesystem(self.mount)
            need(self.filesystem in LOCAL_FILESYSTEMS and declared in (None, self.filesystem),
                 'Checkpoint is not on a verified local filesystem')
            self.root = self.state(self.fd)
            need(stat.S_ISDIR(self.root['mode']), 'Checkpoint must be a directory')
            readable = _read_descriptor(self.fd)
            previous, self.fd = self.fd, readable
            os.close(previous)
            need(self.state(self.fd) == self.root, 'Checkpoint root changed while opening')
            check_deadline(deadline)
        except BaseException:
            os.close(self.fd)
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        os.close(self.fd)

    def state(self, fd):
        value = _stat_signature(os.fstat(fd))
        value['mount_id'] = mount_id(fd)
        need(value['mount_id'] == self.mount, 'Nested filesystem refused before traversal or read')
        return value

    @contextmanager
    def child(self, parent, name, expected=None):
        check_deadline(self.deadline)
        need(name not in ('', '.', '..') and '/' not in name, 'Unsafe checkpoint member')
        before = _stat_signature(os.stat(name, dir_fd=parent, follow_symlinks=False))
        need(before['device'] == self.root['device'], 'Nested filesystem refused before traversal or read')
        anchor = os.open(name, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=parent)
        try:
            after = self.state(anchor)
            need(before == {key: value for key, value in after.items() if key != 'mount_id'},
                 'Checkpoint member changed while opening')
            need(expected is None or after == expected, 'Checkpoint member changed before hashing')
            fd = _read_descriptor(anchor)
            try:
                need(self.state(fd) == after, 'Checkpoint member changed while opening')
                yield fd
            finally:
                os.close(fd)
        finally:
            os.close(anchor)

    @contextmanager
    def member(self, relative, expected):
        parts = Path(relative).parts
        need(0 < len(parts) <= MAX_DEPTH and not Path(relative).is_absolute(), 'Unsafe checkpoint member depth')
        need(self.state(self.fd) == expected['.'], 'Checkpoint root changed')
        def descend(parent, index):
            prefix = str(Path(*parts[:index + 1]))
            return self.child(parent, parts[index], expected[prefix])
        # ExitStack would also work; recursion keeps the open descriptor count depth-bounded.
        @contextmanager
        def visit(parent, index):
            with descend(parent, index) as fd:
                if index + 1 == len(parts):
                    yield fd
                else:
                    need(stat.S_ISDIR(os.fstat(fd).st_mode), 'Nondirectory checkpoint parent')
                    with visit(fd, index + 1) as final:
                        yield final
        with visit(self.fd, 0) as fd:
            yield fd

    def manifest(self):
        root = self.state(self.fd)
        rows = {'.': root}
        def walk(fd, relative, depth):
            check_deadline(self.deadline)
            need(depth <= MAX_DEPTH, 'Checkpoint exceeds directory-depth bound')
            need(self.state(fd) == rows[str(relative)], 'Directory identity changed before scan')
            with os.scandir(fd) as entries:
                for entry in entries:
                    check_deadline(self.deadline)
                    need(len(rows) < MAX_FILES, 'Checkpoint exceeds file-count bound')
                    name = relative / entry.name
                    with self.child(fd, entry.name) as child:
                        state = self.state(child)
                        rows[str(name)] = state
                        if stat.S_ISDIR(state['mode']):
                            walk(child, name, depth + 1)
            need(self.state(fd) == rows[str(relative)], 'Directory identity changed during scan')
        walk(self.fd, Path('.'), 0)
        # Match the publisher's sorted(Path.rglob(...)), not slash-string order.
        return [{'path': str(relative), **rows[str(relative)]}
                for relative in sorted(Path(name) for name in rows)]


def manifest(path, *, local_check=True):
    """Bounded stat evidence suitable for a later frozen recheck; never follows mounts."""
    with LocalTree(path, local_check=local_check) as tree:
        return tree.manifest()


def manifest_sha(rows):
    raw = json.dumps(rows, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    need(len(raw) <= MAX_JSON, 'Checkpoint stat manifest exceeds bound')
    return hashlib.sha256(raw).hexdigest()


class FdReader:
    def __init__(self, fd, name, deadline):
        self.fd, self.name, self.deadline = fd, str(name), deadline
    def fileno(self):
        return self.fd
    def read(self, size):
        check_deadline(self.deadline)
        return os.read(self.fd, size)


def _read_json(tree, relative, expected):
    with tree.member(relative, expected) as fd:
        before = tree.state(fd)
        need(stat.S_ISREG(before['mode']) and before['size'] <= MAX_JSON, 'Missing or oversized metadata')
        raw = FdReader(fd, tree.path / relative, tree.deadline).read(MAX_JSON + 1)
        need(len(raw) <= MAX_JSON and len(raw) == before['size'], 'Metadata size changed or exceeds bound')
        need(tree.state(fd) == before, 'Checkpoint metadata changed during read')
        return json.loads(raw)


def _validate_metadata(tree, receipt, expected):
    metadata = _read_json(tree, '_CHECKPOINT_METADATA', expected)
    need(isinstance(metadata, dict), 'Invalid checkpoint metadata')
    custom = metadata.get('custom_metadata', {})
    need(metadata.get('item_handlers') == {'default': 'orbax.checkpoint._src.handlers.pytree_checkpoint_handler.PyTreeCheckpointHandler'}, 'Unexpected checkpoint handler')
    need(metadata.get('commit_timestamp_nsecs') == receipt['checkpoint_commit_timestamp_nsecs'], 'Checkpoint commit differs')
    need(isinstance(custom, dict) and custom.get('qwen3vl_full_state_schema_version') == 1 and
         custom.get('optimizer_step') == custom.get('total_updates') == receipt['step'] and
         custom.get('rollout_step') == receipt['rollout_step'], 'Full-state counters differ')
    tree_metadata = _read_json(tree, 'default/_METADATA', expected)
    need(isinstance(tree_metadata, dict), 'Invalid Orbax metadata')
    leaves = tree_metadata.get('tree_metadata')
    need(isinstance(leaves, dict) and 4 <= len(leaves) <= MAX_FILES, 'Invalid Orbax tree metadata')
    families = set()
    for leaf in leaves.values():
        need(isinstance(leaf, dict) and isinstance(leaf.get('key_metadata'), list) and leaf['key_metadata'], 'Invalid Orbax leaf key')
        first = leaf['key_metadata'][0]
        need(isinstance(first, dict) and first.get('key_type') == 2 and isinstance(first.get('key'), str), 'Invalid Orbax root key')
        families.add(first['key'])
    need(families == FAMILIES, 'Missing or unexpected full-state family')
    return metadata, sorted(families)


def validate_metadata(path, receipt):
    with LocalTree(path) as tree:
        rows = tree.manifest()
        return _validate_metadata(tree, receipt, _index(rows))


def _index(rows):
    return {row['path']: {key: value for key, value in row.items() if key != 'path'} for row in rows}


class DigestSink(io.RawIOBase):
    def __init__(self, deadline):
        super().__init__()
        self.hash = hashlib.sha256()
        self.size = 0
        self.deadline = deadline
    def writable(self):
        return True
    def tell(self):
        return self.size
    def write(self, data):
        check_deadline(self.deadline)
        self.hash.update(data)
        self.size += len(data)
        return len(data)


def validate_receipt_pins(receipt):
    repository = 'dureduck/qwen3vl-2b-geo3k-full-state-20260905'
    need(receipt.get('repo_id') == repository and receipt.get('transport') == 'huggingface', 'Unexpected checkpoint transport')
    need(isinstance(receipt.get('revision'), str) and re.fullmatch('[0-9a-f]{40}', receipt['revision']), 'Invalid immutable revision')
    need(isinstance(receipt.get('sha256'), str) and re.fullmatch('[0-9a-f]{64}', receipt['sha256']), 'Invalid payload digest')
    need(type(receipt.get('bytes')) is int and receipt['bytes'] > 0, 'Invalid payload size')
    need(type(receipt.get('step')) is int and receipt['step'] in range(20, 249, 4) and
         type(receipt.get('rollout_step')) is int and receipt['rollout_step'] * 4 == receipt['step'], 'Invalid full-state counters')
    need(type(receipt.get('checkpoint_commit_timestamp_nsecs')) is int and receipt['checkpoint_commit_timestamp_nsecs'] > 0, 'Invalid checkpoint commit')
    expected = f"production/checkpoint-{receipt['step']:06d}-{receipt['sha256']}.tar"
    need(receipt.get('filename') == expected, 'Invalid deterministic payload filename')


def verify_local_tree(path, receipt, *, timeout_seconds=600):
    """Prove stable local bytes equal the pinned payload; no semantic restore claim."""
    need(type(timeout_seconds) in (int, float) and 0 < timeout_seconds <= 600, 'Invalid verification timeout')
    deadline = time.monotonic() + timeout_seconds
    path = Path(path)
    need(path.name == str(receipt['step']), 'Checkpoint path/counter mismatch')
    validate_receipt_pins(receipt)
    with LocalTree(path, deadline=deadline) as tree:
        before = tree.manifest()
        expected = _index(before)
        metadata, families = _validate_metadata(tree, receipt, expected)
        # Hardlinks are stored once by TarFile, so count each regular inode once.
        unique = {(row['device'], row['inode']): row['size'] for row in before if stat.S_ISREG(row['mode'])}
        need(sum(unique.values()) <= receipt['bytes'], 'Tree exceeds durable payload size')
        sink = DigestSink(deadline)
        with tarfile.open(fileobj=sink, mode='w', copybufsize=8*1024**2) as archive:
            for row in before:
                if row['path'] == '.':
                    continue
                with tree.member(row['path'], expected) as fd:
                    reader = FdReader(fd, path / row['path'], deadline)
                    info = archive.gettarinfo(fileobj=reader, arcname=str(Path(str(receipt['step'])) / row['path']))
                    need(info is not None and (info.isreg() or info.isdir() or info.islnk()), 'Unexpected archive member')
                    archive.addfile(info, reader if info.isreg() else None)
                    need(tree.state(fd) == expected[row['path']], 'Checkpoint member changed during hashing')
        after = tree.manifest()
        need(before == after, 'Checkpoint tree changed while hashing')
        need(_validate_metadata(tree, receipt, expected) == (metadata, families), 'Checkpoint metadata changed')
        # Reopen the actual path: an anchored FD alone cannot prove it was not renamed.
        with LocalTree(path, local_check=False, deadline=deadline) as current:
            need(current.root == tree.root, 'Checkpoint path identity changed')
        need(sink.size == receipt['bytes'] and sink.hash.hexdigest() == receipt['sha256'], 'Local archive does not match durable full-state payload')
        return dict(local_path=str(path), filesystem=tree.filesystem, local_metadata=metadata,
                    state_families=families, local_archive_sha256=sink.hash.hexdigest(),
                    local_archive_bytes=sink.size, local_manifest_sha256=manifest_sha(after), manifest=after)


def verify_private_payload(client, receipt):
    """Only exact pinned HF metadata reads; no upload, download or repo mutation."""
    validate_receipt_pins(receipt)
    repository = receipt['repo_id']
    info = client.repo_info(repository, revision=receipt['revision'])
    need(info.private is True and info.sha == receipt['revision'], 'Repository privacy or pinned revision changed')
    items = client.get_paths_info(repository, [receipt['filename']], revision=receipt['revision'])
    need(len(items) == 1, 'Pinned durable payload absent or ambiguous')
    item = items[0]
    need(item.path == receipt['filename'] and item.size == receipt['bytes'] and item.lfs and item.lfs.sha256 == receipt['sha256'], 'Pinned durable payload metadata mismatch')
    return dict(hf_repo=repository, hf_revision=info.sha, hf_filename=item.path,
                hf_private=True, hf_size=item.size, hf_lfs_sha256=item.lfs.sha256)
