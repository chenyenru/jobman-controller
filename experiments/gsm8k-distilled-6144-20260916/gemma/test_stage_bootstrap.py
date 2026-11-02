import base64,hashlib,json,subprocess,sys,tempfile,unittest
from pathlib import Path
from stage_bootstrap import REMOTE,ROOT
class StagingTests(unittest.TestCase):
 def run_remote(self,root,name='bootstrap_runtime.py',raw=b'code'):
  q={'name':name,'payload':base64.b64encode(raw).decode(),'sha256':hashlib.sha256(raw).hexdigest()}
  return subprocess.run([sys.executable,'-c',REMOTE.replace(str(ROOT),str(root))],input=json.dumps(q),capture_output=True,text=True)
 def test_exact_retry(self):
  with tempfile.TemporaryDirectory() as d:
   r=Path(d);a=self.run_remote(r);self.assertEqual(a.returncode,0,a.stderr);stamp=(r/'bootstrap_runtime.py').stat().st_mtime_ns;self.assertEqual(self.run_remote(r).returncode,0);self.assertEqual(stamp,(r/'bootstrap_runtime.py').stat().st_mtime_ns)
 def test_credentials_destination_rejected(self):
  with tempfile.TemporaryDirectory() as d:self.assertNotEqual(self.run_remote(Path(d),'.netrc').returncode,0)
 def test_existing_conflict_preserved(self):
  with tempfile.TemporaryDirectory() as d:
   r=Path(d);(r/'bootstrap_runtime.py').write_bytes(b'old');self.assertNotEqual(self.run_remote(r).returncode,0);self.assertEqual((r/'bootstrap_runtime.py').read_bytes(),b'old')
 def test_parent_symlink_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   r=Path(d);(r/'worker-staging').symlink_to(r,target_is_directory=True);self.assertNotEqual(self.run_remote(r,'worker-staging/uv').returncode,0)
if __name__=='__main__':unittest.main()
