"""CPU: is the mb2 encoding (2 rows, ragged images) row-for-row identical to the two mb1 encodings? Same rows as bench_mb2_check rank 0."""
import json,sys
import numpy as np
from qwen3vl import model as model_lib, vision
from qwen3vl.grpo import config as config_lib,data as data_lib,runtime as runtime_lib
from qwen3vl.utils import load_processor,encode_batch
R='/home/rebecca/geo3k-8b-v3-v5p64-20261011'
CONFIG=config_lib.load_config(['--config',f'{R}/config-train.yaml','--set','logging.wandb_enabled=false'])
processor=load_processor(CONFIG.model_id)
size=processor.image_processor.size;size['longest_edge']=CONFIG.max_image_pixels;processor.image_processor.max_pixels=CONFIG.max_image_pixels
cfg=model_lib.ModelConfig.qwen3vl_8b()
ds=data_lib._load_hf_dataset(CONFIG.dataset_id,'train')
rank=int(sys.argv[1]) if len(sys.argv)>1 else 0
rows=[data_lib.PrepareGeo3K().map(dict(ds[100+rank*2+i])) for i in range(2)]
prompts=[data_lib.apply_chat_template(processor,r['question'],CONFIG.system_prompt) for r in rows]
images=[r['image'] for r in rows]
pb=encode_batch(processor,prompts,[[im] for im in images],vcfg=cfg.vision_config,max_length=CONFIG.rollout_prompt_len,padding='max_length',truncation=False,pad_to_multiple_of=128,padding_side='left')
pt=np.asarray(pb.input_tokens,np.int32)
def natural(i,n):
    ids=processor.tokenizer(rows[i]['question']+' Let us think step by step. ',add_special_tokens=False)['input_ids']
    return np.asarray((ids*(n//len(ids)+1))[:n],np.int32)
comps=[natural(0,1500),natural(1,1100)]
enc=lambda idx:data_lib.build_exact_trajectory(processor,[prompts[i] for i in idx],[images[i] for i in idx],pt[idx],[comps[i] for i in idx],vcfg=cfg.vision_config,max_seq_len=3072)
e2,ea,eb=enc([0,1]),enc([0]),enc([1])
out={}
for r,e1 in ((0,ea),(1,eb)):
    for f in ('input_tokens','input_mask','completion_mask'):
        a=np.asarray(getattr(e2,f))[r];b=np.asarray(getattr(e1,f))[0];out[f'row{r}_{f}_equal']=bool(np.array_equal(a,b))
    a=np.asarray(e2.positions)[:,r];b=np.asarray(e1.positions)[:,0];out[f'row{r}_positions_equal']=bool(np.array_equal(a,b))
    if not out[f'row{r}_positions_equal']:
        d=np.argwhere(a!=b);out[f'row{r}_positions_first_diff']=d[:3].tolist();out[f'row{r}_pos_vals']=[a[:,d[0][1]].tolist(),b[:,d[0][1]].tolist()]
rs=vision.split_vision_rows(e2.pixel_values,e2.vision_grid,spatial_merge_size=2)
for r,e1 in ((0,ea),(1,eb)):
    p,g=rs[r];out[f'row{r}_pixels_equal']=bool(np.array_equal(p,np.asarray(e1.pixel_values)))
    for f in ('cos','sin','cu_seqlens','pos_embed_idx','pos_embed_weights','pos_embed_gather','row_token_counts'):
        out[f'row{r}_{f}_equal']=bool(np.array_equal(np.asarray(getattr(g,f)),np.asarray(getattr(e1.vision_grid,f))))
print(json.dumps(out,indent=0))
