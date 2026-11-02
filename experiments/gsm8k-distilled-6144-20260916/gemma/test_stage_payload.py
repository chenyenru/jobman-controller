import base64,hashlib,json,subprocess,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import Mock
from stage_payload import REMOTE,stage_payload

class StagingTests(unittest.TestCase):
 def request(self,root,raw=b'archive'):
  return dict(root=str(root),sha256=hashlib.sha256(raw).hexdigest(),payload=base64.b64encode(raw).decode())
 def run_remote(self,request):return subprocess.run([sys.executable,'-c',REMOTE],input=json.dumps(request),capture_output=True,text=True)
 def test_exact_reuse(self):
  with tempfile.TemporaryDirectory() as tmp:
   req=self.request(Path(tmp)/'staging');a=self.run_remote(req);self.assertEqual(a.returncode,0,a.stderr)
   path=Path(json.loads(a.stdout)['path']);before=path.stat().st_mtime_ns
   b=self.run_remote(req);self.assertEqual(b.returncode,0,b.stderr);self.assertEqual(path.stat().st_mtime_ns,before)
 def test_symlink_parent_rejected(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);(root/'link').symlink_to(root,target_is_directory=True)
   self.assertNotEqual(self.run_remote(self.request(root/'link'/'staging')).returncode,0)
 def test_corruption_not_overwritten(self):
  with tempfile.TemporaryDirectory() as tmp:
   req=self.request(Path(tmp));p=Path(tmp)/('payload-'+req['sha256']+'.tar');p.write_bytes(b'other')
   self.assertNotEqual(self.run_remote(req).returncode,0);self.assertEqual(p.read_bytes(),b'other')
 def test_local_hash_failure_never_transports(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);(root/'a').write_bytes(b'changed');(root/'receipt').write_text(json.dumps(dict(payload=str(root/'a'),sha256='0'*64)))
   transport=Mock()
   with self.assertRaises(ValueError):stage_payload(transport,root/'receipt')
   transport.ssh.assert_not_called()
 def test_current_sealed_payload(self):
  from stage_payload import validate_payload
  root=Path(__file__).resolve().parent
  receipt=json.loads((root/'staging/latest.json').read_text())
  validate_payload(Path(receipt['payload']),receipt)
 def test_manifest_mismatch(self):
  from stage_payload import validate_payload
  root=Path(__file__).resolve().parent
  receipt=json.loads((root/'staging/latest.json').read_text())
  receipt['manifest_sha256']='0'*64
  with self.assertRaises(ValueError):validate_payload(Path(receipt['payload']),receipt)
if __name__=='__main__':unittest.main()
