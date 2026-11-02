import unittest,tempfile,json,hashlib
from pathlib import Path
from history import prune_raw
class HistoryTests(unittest.TestCase):
 def test_absent_prior_worker_history(self):
  with tempfile.TemporaryDirectory() as d:self.assertFalse(prune_raw(Path(d)/'absent'))
 def test_missing_receipt_preserves_raw(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'batch.json').write_text('raw');self.assertFalse(prune_raw(p));self.assertTrue((p/'batch.json').exists())
 def test_verified_archive_allows_prune(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'rollouts.tar.gz').write_bytes(b'saved');(p/'history.json').write_text(json.dumps({'archive_sha256':hashlib.sha256(b'saved').hexdigest()}));(p/'batch.json').write_text('raw');self.assertTrue(prune_raw(p));self.assertFalse((p/'batch.json').exists());self.assertTrue((p/'rollouts.tar.gz').exists())
 def test_corruption_preserves_raw(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'rollouts.tar.gz').write_bytes(b'corrupt');(p/'history.json').write_text(json.dumps({'archive_sha256':'0'*64}));(p/'batch.json').write_text('raw')
   with self.assertRaises(AssertionError):prune_raw(p)
   self.assertTrue((p/'batch.json').exists())
if __name__=='__main__':unittest.main()
