import unittest
from types import SimpleNamespace
from recover_all_ongoing import validate_target
class ExactTargetContract(unittest.TestCase):
 def test_identity_zone_size_and_spot_are_fixed(self):
  expected={'project':'vision-mix','zone':'us-central2-b','accelerator':'v4-8','runtime_version':'tpu-ubuntu2204-base','spot':True}
  r={'tpu_name':'rebecca-exact','queue_name':'queue'};target={'name':'rebecca-exact','queue':'queue','tpu':expected}
  cfg=SimpleNamespace(config=SimpleNamespace(tpu=SimpleNamespace(model_dump=lambda:dict(expected))))
  self.assertTrue(validate_target(r,cfg,target))
  self.assertFalse(validate_target({**r,'tpu_name':'another-tpu'},cfg,target))
  changed=SimpleNamespace(config=SimpleNamespace(tpu=SimpleNamespace(model_dump=lambda:{**expected,'accelerator':'v4-32'})))
  self.assertFalse(validate_target(r,changed,target))
if __name__=='__main__':unittest.main()
