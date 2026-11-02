"""HF fp32 (or bf16 with arg 4 = bf16) logps on the synthetic repeated-text row; report the positions where bf16 differed by up to 10 nats."""
import json,sys
from pathlib import Path
import numpy as np,torch
from PIL import Image
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
M,D,MAXPIX=sys.argv[1],Path(sys.argv[2]),int(sys.argv[3])
torch.set_num_threads(48)
processor=AutoProcessor.from_pretrained(M);size=processor.image_processor.size;size['longest_edge']=MAXPIX;processor.image_processor.max_pixels=MAXPIX
model=Qwen3VLForConditionalGeneration.from_pretrained(M,torch_dtype=(torch.bfloat16 if len(sys.argv)>4 and sys.argv[4]=="bf16" else torch.float32),attn_implementation='eager').eval()
d=json.loads((D/'synth-rank4.json').read_text());img=Image.open(D/'image-rank4.png').convert('RGB')
inputs=processor(text=[d['prompt']],images=[img],return_tensors='pt');ids=inputs['input_ids'][0].numpy()
ours=np.asarray(d['prompt_tokens'][0]);ours=ours[ours!=processor.tokenizer.pad_token_id]
comp=torch.as_tensor(d['completion_a'])
full=torch.cat([inputs['input_ids'],comp[None]],1);kw=dict(inputs);kw['input_ids']=full;kw['attention_mask']=torch.ones_like(full)
with torch.no_grad():logits=model(**kw).logits[0].float()
lg=logits[len(ids)-1:-1];lp=torch.log_softmax(lg,-1).gather(1,comp[:,None])[:,0].numpy()
top=torch.topk(lg,3,-1)
# earlier bench (analysis/correctness bench-4.log, f32 logits): pos -> (ref with bf16 vision boundary, bf16 mb1)
earlier={230:(-14.745,-4.808),670:(-7.543,-0.781),362:(-3.985,-8.16),1022:(-0.015,-2.934),406:(-3.485,-6.315),978:(-0.0,-2.704)}
rows=[dict(pos=p,hf=round(float(lp[p]),3),earlier_ref=r,earlier_bf16=b,hf_top3=[processor.tokenizer.decode([int(t)]) for t in top.indices[p]],
           hf_top3_logits=[round(float(v),3) for v in top.values[p]]) for p,(r,b) in earlier.items()]
print(json.dumps(dict(same_prompt_ids=bool(ids.shape==ours.shape and (ids==ours).all()),rows=rows)),flush=True)
