"""HF reference for the same three probes."""
import sys
from pathlib import Path
import numpy as np,torch
from PIL import Image
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
import json
M=sys.argv[1];OUT=Path(sys.argv[2]);meta=json.loads((OUT/'meta.json').read_text())
torch.set_num_threads(48)
processor=AutoProcessor.from_pretrained(M,use_fast=False)
size=processor.image_processor.size;size['longest_edge']=meta['max_image_pixels'];processor.image_processor.max_pixels=meta['max_image_pixels']
model=Qwen3VLForConditionalGeneration.from_pretrained(M,dtype=torch.float32,attn_implementation='eager').eval()
o=np.load(OUT/'ours-isolate.npz')
t=processor(text=[(OUT/'text-prompt.txt').read_text()],return_tensors='pt')
with torch.no_grad():tl=model(**t).logits[0].float().numpy()
inputs=processor(text=[(OUT/'prompt-0.txt').read_text()],images=[Image.open(OUT/'image-0.png').convert('RGB')],return_tensors='pt')
with torch.no_grad():
    pos,_=model.model.get_rope_index(inputs['input_ids'],inputs['image_grid_thw'],None,attention_mask=inputs['attention_mask'])
    vis=model.model.visual(inputs['pixel_values'],grid_thw=inputs['image_grid_thw'])
emb,deep=(vis[0],vis[1]) if isinstance(vis,tuple) else (vis.last_hidden_state if hasattr(vis,'last_hidden_state') else vis,None)
def lsm(x):x=x-x.max(-1,keepdims=True);return x-np.log(np.exp(x).sum(-1,keepdims=True))
same=np.array_equal(t['input_ids'][0].numpy(),o['text_ids'])
a,b=lsm(tl),lsm(o['text_logits'])
print(f"TEXT-ONLY: same ids {same}; KL mean {(np.exp(a)*(a-b)).sum(-1).mean():.2e} max {(np.exp(a)*(a-b)).sum(-1).max():.2e}; top1 {(tl.argmax(-1)==o['text_logits'].argmax(-1)).mean()*100:.1f}%; max|dlogit| {np.abs(tl-o['text_logits']).max():.4f}")
hp=pos[:,0].numpy();op=o['positions']
print(f"POSITIONS: shapes {hp.shape} {op.shape}; identical {np.array_equal(hp,op)}; differing entries {int((hp!=op).sum()) if hp.shape==op.shape else 'n/a'}")
he=emb.float().numpy();oe=o['vision_tokens'].reshape(he.shape) if o['vision_tokens'].size==he.size else o['vision_tokens']
rel=lambda x,y:float(np.linalg.norm(x-y)/max(np.linalg.norm(y),1e-12))
print(f"VISION TOKENS: shapes {he.shape} {o['vision_tokens'].shape}; rel diff {rel(oe,he) if oe.shape==he.shape else 'shape mismatch'}")
if deep is not None:
    for j,d in enumerate(deep):
        k=f'deepstack_{j}'
        if k in o:
            od=o[k].reshape(d.shape) if o[k].size==d.numel() else o[k];print(f"DEEPSTACK {j}: shapes {tuple(d.shape)} {o[k].shape}; rel diff {rel(od,d.float().numpy()) if od.shape==tuple(d.shape) else 'shape mismatch'}")
print('HF_ISOLATE_DONE')
