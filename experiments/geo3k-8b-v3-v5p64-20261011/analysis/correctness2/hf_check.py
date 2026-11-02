"""Independent fp32 reference: HF transformers Qwen3-VL (PyTorch, CPU, eager attention) teacher-forced on rows dumped by
bench_correctness2.py. Compares HF completion logps with our fp32 Ref, our bf16 mb1/mb2 and the sampler logps.

usage: hf_check.py <model_dir> <rows_dir> <max_image_pixels> <rank> [<rank> ...]
"""
import json,sys
from pathlib import Path
import numpy as np,torch
from PIL import Image
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
M,D,MAXPIX=sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]);ranks=[int(x) for x in sys.argv[4:]]
torch.set_num_threads(48)
processor=AutoProcessor.from_pretrained(M)
size=processor.image_processor.size;size['longest_edge']=MAXPIX;processor.image_processor.max_pixels=MAXPIX
model=Qwen3VLForConditionalGeneration.from_pretrained(M,torch_dtype=torch.float32,attn_implementation='eager').eval()
def st(x,y):d=np.abs(np.asarray(x,np.float64)-np.asarray(y,np.float64));return dict(mean=round(float(d.mean()),5),p99=round(float(np.quantile(d,0.99)),4),max=round(float(d.max()),4))
for r in ranks:
    d=json.loads((D/f'rows-rank{r}.json').read_text());img=Image.open(D/f'image-rank{r}.png').convert('RGB')
    inputs=processor(text=[d['prompt']],images=[img],return_tensors='pt')
    ids=inputs['input_ids'][0].numpy()
    ours_prompt=np.asarray(d['prompt_tokens'][0]);ours_prompt=ours_prompt[ours_prompt!=processor.tokenizer.pad_token_id]
    same=ids.shape==ours_prompt.shape and bool((ids==ours_prompt).all())
    out={}
    for row in ('a','b'):
        comp=np.asarray(d[f'completion_{row}'],np.int64)
        full=torch.cat([inputs['input_ids'],torch.as_tensor(comp)[None]],dim=1)
        kw=dict(inputs);kw['input_ids']=full;kw['attention_mask']=torch.ones_like(full)
        with torch.no_grad():logits=model(**kw).logits[0].float()
        lp=torch.log_softmax(logits[len(ids)-1:-1],dim=-1).gather(1,torch.as_tensor(comp)[:,None])[:,0].numpy()
        top2=torch.topk(logits[len(ids)-1:-1],2,dim=-1).values.numpy();margin=top2[:,0]-top2[:,1]
        ref=np.asarray(d[f'ref_logps_{row}']);mb1=np.asarray(d[f'mb1_logps_{row}'])
        worst=np.argsort(-np.abs(mb1-ref))[:5]
        out[row]=dict(n=len(comp),ours_ref_vs_hf=st(ref,lp),mb1_vs_hf=st(mb1,lp),mb2_vs_hf=st(d[f'mb2_logps_{row}'],lp),sampler_vs_hf=st(d[f'sampler_logps_{row}'],lp),
            worst_mb1=[dict(pos=int(p),hf=round(float(lp[p]),3),ref=round(float(ref[p]),3),mb1=round(float(mb1[p]),3),hf_top2_margin=round(float(margin[p]),3)) for p in worst])
    print(json.dumps(dict(rank=r,same_prompt_ids=same,rows=out)),flush=True)
print('HF_CHECK_DONE',flush=True)
