import importlib.util,json,time
from pathlib import Path
import jax
import jax.sharding as shd
from jax._src.named_sharding import DuplicateSpecError
import numpy as np
r=Path(__file__).parent
spec=importlib.util.spec_from_file_location('prepared_sharding',r/'runtime-source-review/prepared/sharding_utils.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
assert len(jax.devices())==8
mesh=shd.Mesh(np.array(jax.devices()).reshape(8,1),('fsdp','unit'))
x=np.zeros((8,4),dtype=np.float32)
result=m.get_sharding(x,mesh,shd.PartitionSpec(('fsdp','unit'),'unit'))
assert result.spec==shd.PartitionSpec(('fsdp','unit'),None)
actual=jax.device_put(x,result);np.testing.assert_array_equal(actual,x)
try:m.get_sharding(np.zeros((8,8)),mesh,shd.PartitionSpec('fsdp','fsdp'));raise AssertionError('Repeated physical axis accepted')
except DuplicateSpecError:pass
v=dict(checked_at=time.time(),state='CPU_EIGHT_DEVICE_SHARDING_PASSED',singleton_duplicate_removed=True,physical_duplicate_rejected=True,array_values_preserved=True,tpu_smoke_passed=False)
(r/'sft-sharding-validation.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
