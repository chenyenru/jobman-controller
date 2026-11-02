import unittest,tarfile
from hf_bridge import safe_members,publish
from unittest.mock import patch,Mock
class ArchiveGuards(unittest.TestCase):
 def test_foreign_bucket_payload_is_never_read(self):
  api=Mock();api.whoami.return_value={'name':'owner'}
  b=Mock(location='EUROPE-WEST4',location_type='region');client=Mock();client.get_bucket.return_value=b
  spec={'repo':'owner/run','step':16,'source':{},'bucket':'europe','region':'europe-west4'}
  with patch('huggingface_hub.HfApi',return_value=api),patch('google.cloud.storage.Client',return_value=client),patch('hf_bridge.existing',return_value=None),patch('hf_bridge.compute_region',return_value='us-east5'):
   with self.assertRaises(AssertionError):publish(spec)
  b.blob.assert_not_called();b.list_blobs.assert_not_called()
 def test_valid_full_state(self):
  safe_members([tarfile.TarInfo('16/default/_METADATA')],16)
 def test_reject_traversal_and_wrong_checkpoint(self):
  for name in ['../16/file','16/../../secret','/etc/passwd','12/default/a']:
   with self.assertRaises(ValueError):safe_members([tarfile.TarInfo(name)],16)
 def test_reject_links(self):
  m=tarfile.TarInfo('16/link');m.type=tarfile.SYMTYPE
  with self.assertRaises(ValueError):safe_members([m],16)
if __name__=='__main__':unittest.main()

class StreamRestore(unittest.TestCase):
 def archive(self,name='35/weights/file'):
  import io,hashlib
  b=io.BytesIO()
  with tarfile.open(fileobj=b,mode='w') as t:
   m=tarfile.TarInfo(name);m.size=4;t.addfile(m,io.BytesIO(b'data'))
  raw=b.getvalue()
  return raw,dict(repo='test/run',revision='a'*40,path='full-state.tar',step=35,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
 def test_stream_verified_and_idempotent(self):
  import io,tempfile
  from pathlib import Path
  from hf_bridge import restore
  raw,receipt=self.archive()
  with tempfile.TemporaryDirectory() as d,patch('hf_bridge.urllib.request.urlopen',return_value=io.BytesIO(raw)) as get:
   restore(receipt,d);restore(receipt,d)
   self.assertEqual((Path(d)/'35/weights/file').read_bytes(),b'data');self.assertEqual(get.call_count,1)
 def test_bad_hash_never_commits(self):
  import io,tempfile
  from pathlib import Path
  from hf_bridge import restore
  raw,r=self.archive();r['sha256']='0'*64
  with tempfile.TemporaryDirectory() as d,patch('hf_bridge.urllib.request.urlopen',return_value=io.BytesIO(raw)):
   with self.assertRaises(ValueError):restore(r,d)
   self.assertFalse((Path(d)/'35').exists());self.assertFalse(list(Path(d).glob('.restore-35-*')))
 def test_low_disk_fails_before_download(self):
  import tempfile
  from hf_bridge import restore
  from types import SimpleNamespace
  raw,r=self.archive()
  with tempfile.TemporaryDirectory() as d,patch('hf_bridge.shutil.disk_usage',return_value=SimpleNamespace(free=0)),patch('hf_bridge.urllib.request.urlopen') as get:
   with self.assertRaisesRegex(RuntimeError,'INSUFFICIENT_RESTORE_STORAGE'):restore(r,d)
   get.assert_not_called()
 def test_traversal_never_commits(self):
  import io,tempfile
  from pathlib import Path
  from hf_bridge import restore
  raw,r=self.archive('35/../../escape')
  with tempfile.TemporaryDirectory() as d,patch('hf_bridge.urllib.request.urlopen',return_value=io.BytesIO(raw)):
   with self.assertRaises(ValueError):restore(r,d)
   self.assertFalse((Path(d)/'35').exists())
