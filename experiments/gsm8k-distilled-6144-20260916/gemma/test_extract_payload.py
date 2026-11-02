import unittest,tempfile,tarfile,io,json,hashlib,fcntl
from pathlib import Path
from extract_payload import extract
class ExtractionTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.base=Path(self.tmp.name);self.root=self.base/'target';self.archive=self.base/'payload.tar';self.raw=b'code';self.manifest=json.dumps({'files':{'train.py':{'sha256':hashlib.sha256(self.raw).hexdigest(),'bytes':len(self.raw)}}}).encode();self.build()
 def build(self,extra=None):
  with tarfile.open(self.archive,'w') as tar:
   for name,raw in [('train.py',self.raw),('payload-manifest.json',self.manifest)]+(extra or []):
    m=tarfile.TarInfo(name);m.size=len(raw);tar.addfile(m,io.BytesIO(raw))
  self.digest=hashlib.sha256(self.archive.read_bytes()).hexdigest()
 def run_extract(self):return extract(self.archive,self.root,self.digest,hashlib.sha256(self.manifest).hexdigest(),['train.py'])
 def test_install_and_idempotent_retry(self):
  self.run_extract();stamp=(self.root/'train.py').stat().st_mtime_ns;self.run_extract();self.assertEqual((self.root/'train.py').stat().st_mtime_ns,stamp)
 def test_conflict_preserved_before_any_write(self):
  self.root.mkdir();(self.root/'train.py').write_bytes(b'old')
  with self.assertRaises(ValueError):self.run_extract()
  self.assertEqual((self.root/'train.py').read_bytes(),b'old');self.assertFalse((self.root/'payload-manifest.json').exists())
 def test_symlink_rejected(self):
  self.root.mkdir();(self.root/'train.py').symlink_to(self.base/'outside')
  with self.assertRaises(ValueError):self.run_extract()
  self.assertFalse((self.base/'outside').exists())
 def test_traversal_rejected(self):
  self.build([('../outside',b'bad')])
  with self.assertRaises(ValueError):self.run_extract()
  self.assertFalse(self.root.exists())
 def test_worker_lock_excludes_staging(self):
  self.root.mkdir()
  with (self.root/'worker-launch.lock').open('a') as f:
   fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   with self.assertRaises(BlockingIOError):self.run_extract()
  self.assertFalse((self.root/'train.py').exists())
 def test_corrupt_member_rejected(self):
  self.raw=b'bad';self.build()
  with self.assertRaises(ValueError):self.run_extract()
  self.assertFalse(self.root.exists())
if __name__=='__main__':unittest.main()
