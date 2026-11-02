"""HF vision tower layer by layer (CPU fp32) via forward hooks; compares with ours."""
import json,sys
from pathlib import Path
import numpy as np,torch
from PIL import Image
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
M=sys.argv[1];OUT=Path(sys.argv[2]);meta=json.loads((OUT/'meta.json').read_text())
torch.set_num_threads(48)
processor=AutoProcessor.from_pretrained(M,use_fast=False)
size=processor.image_processor.size;size['longest_edge']=meta['max_image_pixels'];processor.image_processor.max_pixels=meta['max_image_pixels']
model=Qwen3VLForConditionalGeneration.from_pretrained(M,dtype=torch.float32,attn_implementation='eager').eval()
v=model.model.visual
inputs=processor(text=[(OUT/'prompt-0.txt').read_text()],images=[Image.open(OUT/'image-0.png').convert('RGB')],return_tensors='pt')
cap={}
def hook(name):
    def f(mod,inp,out):cap[name]=(out[0] if isinstance(out,tuple) else out).detach().float().numpy()
    return f
v.patch_embed.register_forward_hook(hook('patch_embed'))
for i,b in enumerate(v.blocks):b.register_forward_hook(hook(f'block_{i:02d}'))
v.merger.register_forward_hook(hook('merger'))
for j,m in enumerate(v.deepstack_merger_list):m.register_forward_hook(hook(f'deepstack_{j}'))
with torch.no_grad():
    v(inputs['pixel_values'],grid_thw=inputs['image_grid_thw'])
    cap['pos_embed']=v.fast_pos_embed_interpolate(inputs['image_grid_thw']).float().numpy()
cap['after_pos']=cap['patch_embed']+cap['pos_embed']
rel=lambda a,b:float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-12))
order=['patch_embed','pos_embed','after_pos']+[f'block_{i:02d}' for i in range(len(v.blocks))]+['deepstack_0','deepstack_1','deepstack_2','merger']
for tag in ('bf16compute','fp32compute'):
    o=np.load(OUT/f'ours-vision-{tag}.npz');print(f'== ours {tag} vs HF fp32 (relative L2 difference)')
    line=[]
    for k in order:
        if k in o and k in cap:
            a=o[k].reshape(cap[k].shape) if o[k].size==cap[k].size else None
            line.append(f"{k}:{rel(a,cap[k]):.1e}" if a is not None else f"{k}:SHAPE {o[k].shape} vs {cap[k].shape}")
    for i in range(0,len(line),6):print('   '+'  '.join(line[i:i+6]))
print('HF_VISION_DONE')
