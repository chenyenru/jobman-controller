"""Prepare only the existing singleton-axis compatibility fix for pinned SFT."""
import hashlib
import importlib.util
import json
from pathlib import Path
import time

ROOT=Path(__file__).parent
source=ROOT/'runtime-source-review/tunix-pinned/sharding_utils.py'
raw=source.read_bytes()
assert hashlib.sha256(raw).hexdigest()=='14b43cc8f911e3890cf7cd1e73f9be2ab3492f8d6046df98848bd9ed72e980e2'
patcher=Path('/home/rebecca/grpo-gsm8k-20260912/runtime_patch.py')
spec=importlib.util.spec_from_file_location('existing_runtime_patch',patcher)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
text=raw.decode();assert text.count(m.OLD_GET_SHARDING)==1
patched=text.replace(m.OLD_GET_SHARDING,m.NEW_GET_SHARDING)
compile(patched,str(source),'exec')
output=ROOT/'runtime-source-review/prepared';output.mkdir(exist_ok=True)
target=output/'sharding_utils.py';target.write_text(patched)
receipt=dict(prepared_at=time.time(),source=str(source),source_sha256=hashlib.sha256(raw).hexdigest(),patched=str(target),patched_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),reused_patch=str(patcher),patch_sha256=hashlib.sha256(m.NEW_GET_SHARDING.encode()).hexdigest(),installed=False,scope='Only remove repeated size-one mesh axes; retain rejection of repeated physical axes')
(ROOT/'sft-sharding-patch.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
