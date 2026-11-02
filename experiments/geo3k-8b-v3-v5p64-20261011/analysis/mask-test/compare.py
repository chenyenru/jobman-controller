"""Compare tail logits: ours (position mask / index mask) vs HF."""
import json,sys
from pathlib import Path
import numpy as np
OUT=Path(sys.argv[1]);meta=json.loads((OUT/'meta.json').read_text());PREFIX=sys.argv[2] if len(sys.argv)>2 else 'hf'
def lsm(x):x=x-x.max(-1,keepdims=True);return x-np.log(np.exp(x).sum(-1,keepdims=True))
agg={k:[] for k in ('position_mask','index_mask')}
for i in range(meta['n']):
    o=np.load(OUT/f'ours-{i}.npz');h=np.load(OUT/f'{PREFIX}-{i}.npz')
    if not bool(h['same_input_ids']):print(f'example {i}: input_ids differ, skipped');continue
    H=h['tail'];lh=lsm(H)
    print(f"example {i}: {len(o['input_ids'])} tokens, {int(o['n_image_tokens'])} image tokens, {H.shape[0]} text positions after the image")
    for k in agg:
        lo=lsm(o[k]);kl=(np.exp(lh)*(lh-lo)).sum(-1)
        top=(o[k].argmax(-1)==H.argmax(-1)).mean()
        d=np.abs(o[k]-H).max()
        agg[k].append((kl.mean(),kl.max(),top,d))
        print(f'   {k:14s} KL(HF||ours) mean {kl.mean():.2e} max {kl.max():.2e} | top-1 agreement {top*100:.1f}% | max |dlogit| {d:.3f}')
    a=lsm(o['position_mask']);b=lsm(o['index_mask'])
    print(f"   position vs index mask: KL mean {(np.exp(b)*(b-a)).sum(-1).mean():.2e}, top-1 agreement {(o['position_mask'].argmax(-1)==o['index_mask'].argmax(-1)).mean()*100:.1f}%")
for k,v in agg.items():
    if v:v=np.array(v);print(f'ALL {k:14s} mean KL {v[:,0].mean():.2e}  worst KL {v[:,1].max():.2e}  top-1 {v[:,2].mean()*100:.1f}%  max|dlogit| {v[:,3].max():.3f}')
