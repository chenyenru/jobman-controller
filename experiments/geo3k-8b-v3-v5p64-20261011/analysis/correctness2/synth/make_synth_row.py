"""Rebuild the synthetic row of analysis/correctness bench (JAX rank 4, row 0) for an HF fp32 check (CPU, no TPU)."""
import json,sys,numpy as np
from qwen3vl.grpo import config as config_lib,data as data_lib
from qwen3vl.utils import load_processor,encode_batch
from qwen3vl import model as model_lib
R='/home/rebecca/geo3k-8b-v3-v5p64-20261011';OUT=sys.argv[1];rank=4
CONFIG=config_lib.load_config(['--config',f'{R}/config-train.yaml','--set','logging.wandb_enabled=false'])
processor=load_processor(CONFIG.model_id)
size=processor.image_processor.size;size['longest_edge']=CONFIG.max_image_pixels;processor.image_processor.max_pixels=CONFIG.max_image_pixels
ds=data_lib._load_hf_dataset(CONFIG.dataset_id,'train')
row=data_lib.PrepareGeo3K().map(dict(ds[100+rank*2+0]))
prompt=data_lib.apply_chat_template(processor,row['question'],CONFIG.system_prompt)
ids=processor.tokenizer(row['question']+' Let us think step by step. ',add_special_tokens=False)['input_ids']
comp=(ids*(1500//len(ids)+1))[:1500]
row['image'].convert('RGB').save(f'{OUT}/image-rank{rank}.png')
pb=encode_batch(processor,[prompt],[[row['image']]],vcfg=model_lib.ModelConfig.qwen3vl_8b().vision_config,max_length=CONFIG.rollout_prompt_len,padding='max_length',truncation=False,pad_to_multiple_of=128,padding_side='left')
json.dump(dict(rank=rank,prompt=prompt,prompt_tokens=np.asarray(pb.input_tokens).tolist(),completion_a=comp,question=row['question']),open(f'{OUT}/synth-rank{rank}.json','w'))
print('ok',len(comp))
