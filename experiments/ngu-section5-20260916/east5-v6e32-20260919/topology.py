"""Physical placement is independent of the fixed eight-group GRPO batch."""
import json,copy
from pathlib import Path

def topology(accelerator):
    if accelerator=='v6e-32':return dict(accelerator=accelerator,workers=8,devices=32,local_devices=4,data=8,tensor=4,per_device_batch_size=0.25)
    # Same 8 hosts x 4 chips as v6e-32, so the same data8 x tensor4 mapping; 95 GiB/chip leaves ample headroom.
    if accelerator=='v5p-64':return dict(accelerator=accelerator,workers=8,devices=32,local_devices=4,data=8,tensor=4,per_device_batch_size=0.25)
    if accelerator=='v5p-32':return dict(accelerator=accelerator,workers=4,devices=16,local_devices=4,data=8,tensor=2,per_device_batch_size=0.5)
    # fp32 master weights plus fp32 Adam mu/nu and gradient accumulator shard only over
    # tensor, so tensor2 keeps per-chip state equal to v5p-32 (~44 GB of 95 GiB);
    # data8 x tensor1 would need ~88 GB before activations.
    if accelerator=='v5p-16':return dict(accelerator=accelerator,workers=2,devices=8,local_devices=4,data=4,tensor=2,per_device_batch_size=1.0)
    raise ValueError('Unsupported DeepScaleR topology: '+str(accelerator))

def placement():
    claim=json.loads((Path(__file__).parent/'claim.json').read_text())
    return topology(claim['identity']['accelerator'])

def resolved_protocol(protocol,layout):
    p=copy.deepcopy(protocol)
    p['trainer'].update(ici_data_parallelism=layout['data'],ici_tensor_parallelism=layout['tensor'],ici_fsdp_parallelism=1,per_device_batch_size=layout['per_device_batch_size'])
    p['execution_topology']=layout
    assert layout['devices']*layout['per_device_batch_size']==8
    return p
