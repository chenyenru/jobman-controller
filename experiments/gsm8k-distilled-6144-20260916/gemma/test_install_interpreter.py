import unittest,tempfile,tarfile,io,hashlib
from pathlib import Path
from install_interpreter import install
class InterpreterTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name);self.a=self.root/'python.tar.gz';self.d=self.root/'installed';self.build()
 def build(self,extra=None):
  with tarfile.open(self.a,'w:gz') as t:
   m=tarfile.TarInfo('python/bin/python3.12');m.size=4;m.mode=0o755;t.addfile(m,io.BytesIO(b'fake'))
   if extra:t.addfile(extra)
  self.sha=hashlib.sha256(self.a.read_bytes()).hexdigest()
 def test_install_and_verify_existing(self):
  p=Path(install(self.a,self.d,self.sha));self.assertEqual(p.read_bytes(),b'fake');stamp=p.stat().st_mtime_ns;install(self.a,self.d,self.sha);self.assertEqual(p.stat().st_mtime_ns,stamp)
 def test_corrupt_existing_preserved(self):
  p=Path(install(self.a,self.d,self.sha));p.write_bytes(b'other')
  with self.assertRaises(ValueError):install(self.a,self.d,self.sha)
  self.assertEqual(p.read_bytes(),b'other')
 def test_unsafe_member_rejected_before_writes(self):
  self.build(tarfile.TarInfo('../outside'))
  with self.assertRaises(ValueError):install(self.a,self.d,self.sha)
  self.assertFalse(self.d.exists())
 def test_symlink_member_rejected(self):
  m=tarfile.TarInfo('python/link');m.type=tarfile.SYMTYPE;m.linkname='/tmp';self.build(m)
  with self.assertRaises(ValueError):install(self.a,self.d,self.sha)
 def test_checksum_rejected(self):
  with self.assertRaises(ValueError):install(self.a,self.d,'0'*64)
  self.assertFalse(self.d.exists())
if __name__=='__main__':unittest.main()
