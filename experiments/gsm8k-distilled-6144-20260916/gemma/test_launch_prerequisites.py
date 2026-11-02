import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from check_prerequisites import REQUIRED, validate


class LaunchEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'entry.py').write_bytes(b'payload')
        sha = hashlib.sha256(b'payload').hexdigest()
        raw = json.dumps({'files': {'entry.py': {'sha256': sha, 'bytes': 7}}}).encode()
        (self.root / 'payload-manifest.json').write_bytes(raw)
        self.evidence = dict.fromkeys(REQUIRED, True)
        self.evidence.update(verified_at=1000, tpu_name='expected',
                             payload_manifest_sha256=hashlib.sha256(raw).hexdigest(),
                             payload_hashes={'entry.py': sha})

    def test_valid_sealed_payload(self):
        validate(self.root, self.evidence, 'expected', 1060)

    def test_bad_timestamps_rejected(self):
        for timestamp in (float('nan'), float('inf'), True, 1061, 939):
            with self.subTest(timestamp=timestamp), self.assertRaises(RuntimeError):
                validate(self.root, dict(self.evidence, verified_at=timestamp), 'expected', 1060)

    def test_empty_hashes_rejected(self):
        with self.assertRaises(RuntimeError):
            validate(self.root, dict(self.evidence, payload_hashes={}), 'expected', 1060)

    def test_changed_file_rejected(self):
        (self.root / 'entry.py').write_bytes(b'changed')
        with self.assertRaises(RuntimeError):
            validate(self.root, self.evidence, 'expected', 1060)

    def test_changed_manifest_rejected(self):
        (self.root / 'payload-manifest.json').write_text('{}')
        with self.assertRaises(RuntimeError):
            validate(self.root, self.evidence, 'expected', 1060)


if __name__ == '__main__':
    unittest.main()
