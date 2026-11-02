"""TPU-local topology discovery and concurrent two-group collective test."""
import json
import os
from pathlib import Path
import socket
import sys
import urllib.request


def metadata(key):
    req=urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/'+key,
                               headers={'Metadata-Flavor':'Google'})
    with urllib.request.urlopen(req,timeout=10) as response:return response.read().decode().strip()


def main():
    phase=sys.argv[1]
    if phase=='discover':
        from libtpu import sdk
        coords=[list(c.coordinates()) for c in sdk.slice.get_chip_coordinates()]
        coords=[c+[0] if len(c)==2 else c for c in coords]
        value=dict(worker=int(os.environ['PHYSICAL_WORKER']),instance_name=metadata('name'),
                   boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),coordinates=coords)
    elif phase=='collective':
        from tpu_partition import configure_from_environment,initialize_jax,validate_partition
        assignment=configure_from_environment()
        import jax
        import jax.numpy as jnp
        import numpy as np
        initialize_jax(jax,assignment)
        rank=int(os.environ['JOBMAN_TPU_LOGICAL_RANK']);group=assignment['group']
        expected=8*(1000*(group+1))+28
        reduce=jax.pmap(lambda x:jax.lax.psum(x,'chips'),axis_name='chips')
        for _ in range(3):
            result=np.asarray(reduce(jnp.full((4,),1000*(group+1)+rank,dtype=jnp.int32)))
            if result.shape!=(4,) or not np.all(result==expected*4):
                raise RuntimeError('cross-group contamination or incorrect collective membership')
        value=dict(group=group,rank=rank,physical_worker=validate_partition(assignment)[rank]['worker'],
                   boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                   process_count=jax.process_count(),device_count=jax.device_count(),
                   local_device_count=jax.local_device_count(),sentinel_sum=expected,rounds=3)
        jax.distributed.shutdown()
    else:raise ValueError('invalid isolation phase')
    print('PARTITION_RESULT='+json.dumps(value,sort_keys=True),flush=True)


if __name__=='__main__':main()
