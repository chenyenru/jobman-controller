"""Run in a datasets/transformers environment; outputs exact shared order."""
from pathlib import Path
import json,hashlib,re
from datasets import load_dataset,load_from_disk,Dataset
from huggingface_hub import snapshot_download
R=Path(__file__).resolve().parent;p=json.loads((R/'protocol.json').read_text())
order=json.loads((R/'train-order.json').read_text());assert len(order)==10240
assert hashlib.sha256((R/'train-order.json').read_bytes()).hexdigest()==p['train_order_sha256']
ds=load_from_disk(str(R/'dataset')) if (R/'dataset/dataset_dict.json').exists() else load_dataset(p['dataset']['id'],revision=p['dataset']['revision'])
snapshot_download(p['model']['id'],revision=p['model']['revision'],local_dir=R/'model',allow_patterns=['*.json','*.safetensors','*.txt','*.jinja'])
def convert(example,idx,split):
    question=re.sub(r'^\s*<image>\s*','',example['problem'],count=1).strip()+' '+p['instruction']
    # VERL expands this marker into one image content item, identical to TPU.
    return dict(data_source='hiyouga/geometry3k',prompt=[dict(role='system',content=p['system_prompt']),dict(role='user',content='<image>'+question)],images=example['images'],ability='math',reward_model={'style':'rule','ground_truth':str(example['answer'])},extra_info=dict(index=idx,split=split,manifest_sha256=hashlib.sha256((R/'protocol.json').read_bytes()).hexdigest()))
out=R/'verl-data';out.mkdir(exist_ok=True)
for split,indices in [('train',order),('test',list(range(601)))]:
    ds[split].select(indices).map(lambda e,i:convert(e,indices[i],split),with_indices=True,remove_columns=ds[split].column_names).to_parquet(str(out/(split+'.parquet')))
print('VERL data ready: 20 fixed batches, 601 held-out examples')
