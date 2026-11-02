import json,types,unittest
import gemma_rollout_audit as audit

CFG=types.SimpleNamespace(solution_start_token='<answer>',solution_end_token='</answer>')

def fake_check_numbers(prompts,completions,answer,tmvp_config,**kw):
 # Built-in semantics: score only the LAST answer block.
 out=[]
 for c,a in zip(completions,answer,strict=True):
  blocks=audit.answer_blocks(c,'<answer>','</answer>')
  out.append(1.0 if blocks and blocks[-1].strip() in json.loads(a) else 0.0)
 assert len(kw['question'])==len(completions)
 return out

class AnyTurn(unittest.TestCase):
 def score(self,completions,answers):
  f=audit.any_turn(fake_check_numbers)
  return f(['p']*len(completions),completions,answers,CFG,question=['q']*len(completions))
 def test_correct_first_turn_survives_wrong_fabricated_turn(self):
  c='<answer>3</answer><turn|>\n<|turn>user\n...<answer>7</answer>'
  self.assertEqual(self.score([c],['["3"]']),[1.0])
 def test_correct_in_later_turn_counts(self):
  self.assertEqual(self.score(['<answer>7</answer> x <answer>3</answer>'],['["3"]']),[1.0])
 def test_no_correct_block(self):
  self.assertEqual(self.score(['<answer>7</answer><answer>8</answer>'],['["3"]']),[0.0])
 def test_no_block_scored_as_before(self):
  self.assertEqual(self.score(['no tags'],['["3"]']),[0.0])
 def test_alignment_across_batch(self):
  self.assertEqual(self.score(['<answer>1</answer><answer>2</answer>','<answer>5</answer>','none'],['["2"]','["4"]','["0"]']),[1.0,0.0,0.0])
 def test_install_idempotent(self):
  m=types.SimpleNamespace(check_numbers=fake_check_numbers)
  audit.install_any_turn_accuracy(m);first=m.check_numbers;audit.install_any_turn_accuracy(m)
  self.assertIs(m.check_numbers,first);self.assertEqual(m.check_numbers.__name__,'fake_check_numbers')

class FakeBlob:
 def __init__(s,store,name):s.store,s.name=store,name
 def upload_from_string(s,body,content_type,if_generation_match,timeout):
  if s.store.fail:raise RuntimeError('503')
  assert if_generation_match==0 and s.name not in s.store.objects
  s.store.objects[s.name]=body
class FakeClient:
 def __init__(s):s.objects={};s.fail=False;s.buckets=[]
 def bucket(s,name):s.buckets.append(name);return types.SimpleNamespace(blob=lambda n:FakeBlob(s,n))

class Uploader(unittest.TestCase):
 def make(self,client):
  return audit.RolloutUploader('gs://rebecca_east5/a/run','abcdef0123456789'*2,'us-east5-a',233,client=client)
 def step(self,u,step):
  u.add(audit.rows_for(['p'],['c'],['a'],[1.0]));u.after_update(step)
 def test_one_object_per_five_steps(self):
  c=FakeClient();u=self.make(c)
  for s in range(1,11):self.step(u,s)
  self.assertEqual(sorted(c.objects),['a/run/rollouts/abcdef012345/steps-0001-0005.jsonl','a/run/rollouts/abcdef012345/steps-0006-0010.jsonl'])
  rows=[json.loads(l) for l in c.objects['a/run/rollouts/abcdef012345/steps-0001-0005.jsonl'].splitlines()]
  self.assertEqual([r['optimizer_step'] for r in rows],[1,2,3,4,5])
 def test_resume_mid_window_and_final_step(self):
  c=FakeClient();u=self.make(c)
  for s in range(99,101):self.step(u,s)
  for s in range(231,234):self.step(u,s)
  self.assertEqual(sorted(k.rsplit('/',1)[1] for k in c.objects),['steps-0099-0100.jsonl','steps-0231-0233.jsonl'])
 def test_failed_upload_is_retried_next_window(self):
  c=FakeClient();u=self.make(c);c.fail=True
  for s in range(1,6):self.step(u,s)
  self.assertEqual(c.objects,{});c.fail=False
  for s in range(6,11):self.step(u,s)
  self.assertEqual([k.rsplit('/',1)[1] for k in c.objects],['steps-0001-0010.jsonl'])
 def test_cross_region_refused(self):
  with self.assertRaises(RuntimeError):audit.RolloutUploader('gs://rebecca_east5/a','x'*32,'europe-west4-a',233,client=FakeClient())
  self.assertIsNone(audit.install_uploader('gs://rebecca_central1/a','x'*32,'us-east5-a',233))
 def test_output_directory(self):
  self.assertEqual(audit.output_directory(['x.yml','base_output_directory=gs://b/p/','run_name=r']),'gs://b/p')

if __name__=='__main__':unittest.main()
