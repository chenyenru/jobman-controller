import copy,hashlib,json,unittest
from replacement_manifest import validate,BUCKET,PREFIX,REQUIRED

class Validation(unittest.TestCase):
    def setUp(self):
        self.m=dict(usable_for_training=True,optimizer_step=12,protocol_hash='approved',region='europe-west4',bucket=BUCKET,prefix=PREFIX+'/step-00012',raw_responses_included=False,files=[dict(path=p,generation=1,size=1,crc32c='AAAAAA==') for p in sorted(REQUIRED)])
    def check(self,m=None,**changes):
        raw=json.dumps(m or self.m).encode();r=dict(optimizer_step=12,manifest_uri=f'gs://{BUCKET}/{PREFIX}/step-00012/COMMITTED.json',manifest_sha256=hashlib.sha256(raw).hexdigest(),protocol_hash='approved');r.update(changes);return validate(raw,r,'approved')
    def test_valid(self):self.assertEqual(self.check()['optimizer_step'],12)
    def test_receipt_hash_step_and_region(self):
        for kw in [dict(manifest_sha256='changed'),dict(optimizer_step=0),dict(protocol_hash='other'),dict(manifest_uri='gs://other/COMMITTED.json')]:
            with self.subTest(kw=kw),self.assertRaises(ValueError):self.check(**kw)
    def test_missing_optimizer_metadata(self):
        m=copy.deepcopy(self.m);m['files']=[f for f in m['files'] if f['path']!='training/_METADATA']
        with self.assertRaises(ValueError):self.check(m)
    def test_unsafe_paths_generation_and_response_scope(self):
        for extra in [dict(path='../x',generation=1,size=0,crc32c='AAAAAA=='),dict(path='batch.json',generation=1,size=0,crc32c='AAAAAA=='),dict(path='training/data',generation=0,size=0,crc32c='AAAAAA=='),self.m['files'][0]]:
            m=copy.deepcopy(self.m);m['files'].append(extra)
            with self.subTest(extra=extra),self.assertRaises(ValueError):self.check(m)
if __name__=='__main__':unittest.main()
