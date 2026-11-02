"""HF transformers reference (PyTorch, CPU, fp32) on the prompts/images written by ours_prep_and_forward.py.

usage: hf_forward.py <model_dir> <out_dir> [slow|fast] [prefix]
"""
import json,sys
from pathlib import Path
import numpy as np,torch
from PIL import Image
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
M=sys.argv[1];OUT=Path(sys.argv[2]);meta=json.loads((OUT/'meta.json').read_text())
FAST=(sys.argv[3]=='fast') if len(sys.argv)>3 else True;PREFIX=sys.argv[4] if len(sys.argv)>4 else 'hf'
torch.set_num_threads(48)
processor=AutoProcessor.from_pretrained(M,use_fast=FAST)
print('image processor',type(processor.image_processor).__name__,flush=True)
size=processor.image_processor.size;size['longest_edge']=meta['max_image_pixels'];processor.image_processor.max_pixels=meta['max_image_pixels']
model=Qwen3VLForConditionalGeneration.from_pretrained(M,torch_dtype=torch.float32,attn_implementation='eager').eval()
for i in range(meta['n']):
    prompt=(OUT/f'prompt-{i}.txt').read_text();img=Image.open(OUT/f'image-{i}.png').convert('RGB')
    inputs=processor(text=[prompt],images=[img],return_tensors='pt')
    ours=np.load(OUT/f'ours-{i}.npz')
    ids=inputs['input_ids'][0].numpy()
    same=ids.shape==ours['input_ids'].shape and bool((ids==ours['input_ids']).all())
    with torch.no_grad():logits=model(**inputs).logits[0].float().numpy()
    s=int(ours['tail_start'])
    np.savez(OUT/f'{PREFIX}-{i}.npz',input_ids=ids,tail=logits[s:],same_input_ids=same,pixel_values=inputs['pixel_values'].numpy())
    print(f'example {i}: L={len(ids)} same input_ids as ours: {same}',flush=True)
print('HF_DONE',flush=True)
