import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import sys;sys.path.insert(0,'/home/rebecca/controller/central-recovery-20260920')
import regional_reads
import regional_plan
from regional_plan import resolve, RestorePending

SOURCE='gs://rebecca_europe_west4/afterpretraining/grpo-gsm8k/run'
DEST_ACTOR='afterpretraining/grpo-gsm8k/run/job/checkpoints/actor'


class FakeBlob:
 def __init__(self,bucket,name):self.key=(bucket,name)
 def exists(self):return self.key in FakeClient.objects


class FakeBucket:
 def __init__(self,name):self.name=name
 def blob(self,name):return FakeBlob(self.name,name)


class FakeClient:
 objects=set()
 def bucket(self,name):return FakeBucket(name)


def committed(bucket,step):
 return {(bucket,f'{DEST_ACTOR}/{step}/_CHECKPOINT_METADATA'),(bucket,f'{DEST_ACTOR}/{step}/commit_success.txt')}


class RegionalPlan(unittest.TestCase):
 def setUp(self):
  tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);self.root=Path(tmp.name)
  self.plan={'env':{'TPU_ZONE':'europe-west4-a'},'command':['a=1'],'entry_sha256':'x','output_uri':SOURCE,
             'job_id':'job','experiment_id':'exp','resume_request':{'step':2}}
  self.state={'last_optimizer_step':49,'history':[{'resolved_plan':copy.deepcopy(self.plan)}]}
  self.central={'name':'projects/p/locations/us-central1-b/nodes/x','acceleratorType':'v6e-16'}
  FakeClient.objects=set()
  def query(bucket,exists=(),read=()):
   self.queried_buckets.append(bucket)
   return {'exists':{n:(bucket,n) in FakeClient.objects for n in exists},'text':{}}
  self.queried_buckets=[]
  patcher=patch('regional_reads.query',query);patcher.start();self.addCleanup(patcher.stop)

 def resolve(self,node=None):return resolve(self.plan,self.state,node or self.central,self.root)

 def receipt(self,step):
  (self.root/'regional-restore.json').write_text(json.dumps({'step':step,'source_output_uri':SOURCE,'revision':'a'*40}))

 def test_same_region_is_unchanged(self):
  node={'name':'projects/p/locations/europe-west4-a/nodes/x','acceleratorType':'v6e-16'}
  r=self.resolve(node);self.assertNotIn('regional_restore',r);self.assertNotIn('regional_fallback',r)

 def test_exact_step_already_in_destination_needs_no_transfer(self):
  FakeClient.objects|=committed('rebecca_central1',49)
  r=self.resolve();self.assertNotIn('regional_restore',r);self.assertNotIn('regional_fallback',r)
  self.assertTrue(r['regional_origin']['already_committed_in_destination'])

 def test_within_ten_steps_resumes_region_local(self):
  FakeClient.objects|=committed('rebecca_central1',40)|committed('rebecca_central1',44)
  r=self.resolve();fb=r['regional_fallback']
  self.assertEqual((fb['from_step'],fb['to_step'],fb['lost_steps']),(49,44,5))
  self.assertNotIn('regional_restore',r);self.assertTrue(r['output_uri'].startswith('gs://rebecca_central1/'))
  self.assertFalse((self.root/'regional-publication-needed.json').exists())

 def test_partial_commit_is_not_a_checkpoint(self):
  FakeClient.objects|={('rebecca_central1',f'{DEST_ACTOR}/45/_CHECKPOINT_METADATA')}
  with self.assertRaises(RestorePending):self.resolve()

 def test_beyond_ten_steps_requests_hf_publication(self):
  FakeClient.objects|=committed('rebecca_central1',38)
  with self.assertRaises(RestorePending):self.resolve()
  request=json.loads((self.root/'regional-publication-needed.json').read_text())
  self.assertEqual((request['step'],request['source_region'],request['destination_region']),(49,'europe-west4','us-central1'))

 def test_exact_hf_receipt_preferred_over_lossy_local(self):
  FakeClient.objects|=committed('rebecca_central1',44);self.receipt(49)
  r=self.resolve();self.assertEqual(r['regional_restore']['step'],49);self.assertNotIn('regional_fallback',r)


 def moved_to_central(self):
  # The branch was already placed in us-central1 via a regional restore that never committed there.
  moved=copy.deepcopy(self.plan);moved['env']['TPU_ZONE']='us-central1-b';moved['output_uri']=SOURCE.replace('rebecca_europe_west4','rebecca_central1')
  moved['regional_origin']={'source_region':'europe-west4','destination_region':'us-central1','source_output_uri':SOURCE,'required_step':49}
  self.state['history'].append({'resolved_plan':moved})

 def test_third_region_uses_upstream_lineage_for_receipt(self):
  self.moved_to_central();self.receipt(49)
  east={'name':'projects/p/locations/us-east5-b/nodes/x','acceleratorType':'v6e-16'}
  r=self.resolve(east);self.assertEqual(r['regional_restore']['step'],49)
  self.assertEqual(r['regional_origin']['source_region'],'europe-west4')

 def test_third_region_requests_publication_from_where_step_lives(self):
  self.moved_to_central()
  east={'name':'projects/p/locations/us-east5-b/nodes/x','acceleratorType':'v6e-16'}
  with self.assertRaises(RestorePending):self.resolve(east)
  request=json.loads((self.root/'regional-publication-needed.json').read_text())
  self.assertEqual((request['source_region'],request['source_output_uri']),('europe-west4',SOURCE))


 def test_inherited_seed_not_carried_into_a_region_that_already_has_the_step(self):
  self.moved_to_central();self.state['history'][-1]['resolved_plan']['regional_restore']={'step':49}
  FakeClient.objects|=committed('rebecca_europe_west4',49)
  europe={'name':'projects/p/locations/europe-west4-a/nodes/x','acceleratorType':'v6e-16'}
  r=self.resolve(europe);self.assertNotIn('regional_restore',r);self.assertTrue(r['regional_origin']['already_committed_in_destination'])


 def test_destination_checks_are_one_region_local_query(self):
  FakeClient.objects|=committed('rebecca_central1',44)
  self.resolve();self.assertEqual(self.queried_buckets,['rebecca_central1'])


if __name__=='__main__':unittest.main()
