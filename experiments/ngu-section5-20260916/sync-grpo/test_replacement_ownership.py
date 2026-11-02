import tempfile,unittest
from pathlib import Path
import replacement_ownership as m
class Ownership(unittest.TestCase):
 def test_services_require_exact_unit(self):
  self.assertTrue(m.platform_process(None,'/usr/bin/containerd',['containerd.service']))
  self.assertFalse(m.platform_process(None,'/usr/bin/containerd',['training.service']))
 def test_python_script_identity(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t);(p/'cmdline').write_bytes(b'python3\0/usr/bin/networkd-dispatcher\0--run-startup-triggers\0')
   self.assertTrue(m.platform_process(p,'/usr/bin/python3.10',['networkd-dispatcher.service']))
   (p/'cmdline').write_bytes(b'python3\0/train.py\0')
   self.assertFalse(m.platform_process(p,'/usr/bin/python3.10',['networkd-dispatcher.service']))
   self.assertFalse(m.platform_process(p,'/usr/bin/python3.10',['apt-daily.service']))
 def test_unknown_container_rejected(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t);(p/'cmdline').write_bytes(b'worker\0');(p/'cgroup').write_text('0::/docker/unknown')
   m.PLATFORM_CONTAINERS=[]
   self.assertFalse(m.platform_process(p,'/train',[]))
 def test_source_retains_uncertainty(self):
  s=m.source();compile(s,'remote','exec')
  self.assertIn('pids == [] and not processes and not uncertain',s)
  self.assertIn('if before[19] != after[19]',s)
if __name__=='__main__':unittest.main()
