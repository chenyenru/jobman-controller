"""Exercise the actual manifest loader without cloud requests or TPU imports."""
import ast,hashlib,json,unittest
from pathlib import Path
from types import SimpleNamespace
from test_replacement_manifest import Validation

class LoaderGate(unittest.TestCase):
    def setUp(self):
        fixture=Validation();fixture.setUp();self.m=fixture.m
        self.raw=json.dumps(self.m).encode()
        prefix=self.m['prefix'];self.receipt=dict(optimizer_step=12,protocol_hash='approved',manifest_uri='gs://rebecca_europe_west4/'+prefix+'/COMMITTED.json',manifest_sha256=hashlib.sha256(self.raw).hexdigest())
        self.names=[]
        def blob(name):
            self.names.append(name);return SimpleNamespace(download_as_bytes=lambda:self.raw)
        tree=ast.parse(Path(__file__).with_name('checkpoint_io.py').read_text())
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='manifest')
        env=dict(json=json,hashlib=hashlib,PREFIX=prefix.rsplit('/',1)[0],bucket=lambda:SimpleNamespace(name='rebecca_europe_west4',blob=blob),config=lambda:{'protocol_hash':'approved'})
        exec(compile(ast.Module(body=[node],type_ignores=[]),'checkpoint_io.py','exec'),env);self.loader=env['manifest']
    def test_pinned_manifest(self):
        self.assertEqual(self.loader(12,receipt=self.receipt)[1],self.m)
        self.assertEqual(self.names,[self.m['prefix']+'/COMMITTED.json'])
    def test_hash_mismatch(self):
        self.receipt['manifest_sha256']='changed'
        with self.assertRaises(ValueError):self.loader(12,receipt=self.receipt)
    def test_same_host_compatible(self):self.assertEqual(self.loader(12)[1],self.m)
if __name__=='__main__':unittest.main()
