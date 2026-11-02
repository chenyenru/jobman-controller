"""CPU-only exact Geo3K prompt/vision shape audit using the trainer processor."""
import json
from pathlib import Path
from datasets import load_from_disk
from qwen3vl.grpo.data import PrepareGeo3K, apply_chat_template
from qwen3vl.utils import load_processor

root=Path('/home/rebecca/four-experiments-20260905/geo3k')
dataset=load_from_disk(str(root/'dataset'))['train']
processor=load_processor(str(root/'model'))
processor.image_processor.size['longest_edge']=262144
processor.image_processor.max_pixels=262144
transform=PrepareGeo3K()
maximum=0;max_patches=0;violations=[]
for index,source in enumerate(dataset):
    row=transform.map(source)
    prompt=apply_chat_template(processor,row['question'],'You are a helpful assistant.')
    encoded=processor(text=[prompt],images=[row['image']],padding=False,truncation=False,return_tensors=None)
    length=len(encoded['input_ids'][0])
    grid=encoded['image_grid_thw'][0]
    patches=int(grid[0])*int(grid[1])*int(grid[2])
    maximum=max(maximum,length);max_patches=max(max_patches,patches)
    if length>1024 or patches>1024:
        violations.append({'index':index,'tokens':length,'patches':patches})
    if (index+1)%250==0:print('AUDITED',index+1,flush=True)
report={'rows':len(dataset),'split':'train','max_prompt_tokens':maximum,'max_image_patches':max_patches,
        'prompt_cap':1024,'patch_cap':1024,'violations':violations,'dataset_revision':'fd21e533e1e50d0662a2bf7b223e60511bd5f8b7'}
(root/'prompt-audit.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
assert len(dataset)==2101 and not violations, 'Production dataset does not fit configured caps'
