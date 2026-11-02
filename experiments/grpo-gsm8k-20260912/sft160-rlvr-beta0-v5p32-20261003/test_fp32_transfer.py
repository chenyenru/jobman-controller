import unittest
from gemma_production_safe_transfer import plan_transfer
class A:
 def __init__(s,shape,dtype):s.shape=tuple(shape);s.dtype=dtype
class T(unittest.TestCase):
 def test_fp32_master_to_bf16_rollout_is_planned_as_cast(self):
  k=('model','layers_0','w')
  plan=plan_transfer({k:A((4,4),'float32')},{k:A((4,4),'bfloat16')},{})
  self.assertEqual(plan[0]['rule'],'exact');self.assertTrue(plan[0]['cast'])
 def test_same_dtype_needs_no_cast(self):
  k=('model','layers_0','w')
  self.assertFalse(plan_transfer({k:A((4,4),'bfloat16')},{k:A((4,4),'bfloat16')},{})[0]['cast'])
 def test_other_dtype_mismatches_still_rejected(self):
  k=('model','layers_0','w')
  with self.assertRaises(ValueError):plan_transfer({k:A((4,4),'float16')},{k:A((4,4),'bfloat16')},{})
  with self.assertRaises(ValueError):plan_transfer({k:A((4,4),'bfloat16')},{k:A((4,4),'float32')},{})
if __name__=='__main__':unittest.main()
