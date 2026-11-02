import json,unittest
from types import SimpleNamespace
import regional_reads as rr


class RegionalReads(unittest.TestCase):
 def setUp(self):
  self.calls=[]
  def run(args,**kw):
   self.calls.append((args,json.loads(kw['input'])))
   return SimpleNamespace(returncode=0,stdout='noise\n'+json.dumps({'exists':{'a':True},'text':{}}),stderr='')
  self.run=run

 def test_same_region_bucket_read_on_this_machine(self):
  out=rr.query('rebecca_east5',exists=['a'],run=self.run,here='us-east5')
  args,q=self.calls[0]
  self.assertNotEqual(args[0],'gcloud');self.assertEqual(q['region'],'us-east5');self.assertTrue(out['exists']['a'])

 def test_other_region_bucket_read_on_that_regions_relay(self):
  rr.query('rebecca_central1',exists=['a'],run=self.run,here='us-east5')
  args,q=self.calls[0]
  relay=json.loads(rr.CONFIG.read_text())['checkpoint_relays']['us-central1']
  self.assertEqual(args[:4],['gcloud','compute','ssh','rebecca@'+relay['instance']])
  self.assertIn('--zone='+relay['zone'],args);self.assertTrue(args[-1].startswith('--command='+relay['python']))
  self.assertEqual(q['region'],'us-central1')

 def test_every_configured_relay_is_in_its_own_region(self):
  relays=json.loads(rr.CONFIG.read_text())['checkpoint_relays']
  for region,relay in relays.items():
   self.assertEqual(relay['zone'].rsplit('-',1)[0],region);self.assertIn('python',relay)

 def test_reader_refuses_a_bucket_outside_the_stated_region(self):
  self.assertIn("assert b.location.lower()==q['region']",rr.READER)

 def test_failure_raises(self):
  fail=lambda args,**kw:SimpleNamespace(returncode=1,stdout='',stderr='denied')
  with self.assertRaises(RuntimeError):rr.query('rebecca_europe_west4',read=['x'],run=fail,here='us-east5')


if __name__=='__main__':unittest.main()
