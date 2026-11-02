import tempfile,json,base64
from pathlib import Path
import checkpoint_io as c
root=Path(tempfile.mkdtemp());c.R=root;c.phase=lambda *a,**k:None
w=root/'step-00000';(w/'training').mkdir(parents=True);(w/'weights').mkdir();(w/'training/proof').write_text('keep')
(w/'durable.json').write_text(json.dumps({'manifest_sha256':'expected'}));c.manifest=lambda step:(None,{},'wrong')
try:c.evict_loaded_previous(1);raise RuntimeError('mismatch must refuse deletion')
except AssertionError:pass
assert (w/'training/proof').read_text()=='keep'
c.manifest=lambda step:(None,{},'expected');c.evict_loaded_previous(1);assert not (w/'training').exists()
# Download must refuse path traversal and must retain conflicting completed data.
for path in ['../outside','/outside']:
 c.manifest=lambda step:(None,{'files':[{'path':path}]},'x')
 try:c.restore(1);raise RuntimeError('unsafe path accepted')
 except AssertionError:pass
(w/'batch.json').write_text('completed-work')
c.manifest=lambda step:(None,{'files':[{'path':'batch.json','size':1,'crc32c':'bad'}]},'x')
try:c.restore(1);raise RuntimeError('conflicting completed work accepted')
except RuntimeError as e:assert 'Refusing to overwrite' in str(e)
assert (w/'batch.json').read_text()=='completed-work'
# Keep two most recent checkpoints without even consulting storage.
c.manifest=lambda step:(_ for _ in ()).throw(AssertionError('must not retire recent checkpoint'))
c.retire_old(1);c.retire_old(2)
print('Checkpoint deletion fencing, restore path/data protection, and two-checkpoint retention PASS')

# Early-arriving metadata must not turn an interrupted download into a complete restore.
for name in ['weights/_METADATA','training/_METADATA','update.json','restore-in-progress.json']:
 f=w/name;f.parent.mkdir(exist_ok=True,parents=True);f.write_text('{}')
c.manifest=lambda step:(_ for _ in ()).throw(RuntimeError('restore-required'))
try:c.restore(1);raise AssertionError('partial restore was incorrectly accepted')
except RuntimeError as e:assert str(e)=='restore-required'
print('Interrupted restore cannot be mistaken for a committed checkpoint: PASS')
