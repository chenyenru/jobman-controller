import copy,unittest
from production_gate import validate
class Gate(unittest.TestCase):
 def test_requires_all_evidence(self):
  d={'optimizer_step':13,'protocol_hash':'p','manifest_sha256':'hash','manifest_uri':'gs://rebecca_europe_west4/ngu-sync-grpo/qwen3-4b-base-deepscaler-sync-grpo-20260917/step-00013/COMMITTED.json'}
  s={'run_id':'r','state':'UPDATE_AND_DURABILITY_VERIFIED_TEXT_REVIEW_REQUIRED','optimizer_step':13,'durable':d,'protocol_hash':'p'}
  w={'run_id':'r','exit_code':0};r=dict(run_id='r',batch_sha256='batch',**{k:True for k in ['text_review_passed','prompt_alignment_passed','decoding_passed','reward_recheck_passed']})
  self.assertEqual(validate(s,w,d,r,'r','p')['from_optimizer_step'],13)
  for obj,key,value in [(s,'optimizer_step',12),(w,'exit_code',None),(r,'text_review_passed',False),(d,'manifest_uri','gs://other/step13'),(w,'run_id','other')]:
   old=obj[key];obj[key]=value
   with self.assertRaises(ValueError):validate(s,w,d,r,'r','p')
   obj[key]=old
if __name__=='__main__':unittest.main()
