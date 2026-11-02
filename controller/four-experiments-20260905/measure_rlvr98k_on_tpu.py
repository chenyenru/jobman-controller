"""CPU-only prompt measurement; private data stays on the producing East5 TPU."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import urllib.request
from collections import Counter

def main():
    request = urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone', headers={'Metadata-Flavor':'Google'})
    zone = urllib.request.urlopen(request, timeout=10).read().decode().rsplit('/',1)[-1]
    if zone != 'us-east5-a':
        raise RuntimeError('measurement must run on the selected East5 TPU')
    root = Path('/home/rebecca/rlvr98k-prompt-preflight-20260907')
    if subprocess.check_output(['findmnt','-T','/home/rebecca','-n','-o','FSTYPE'],text=True).strip() not in {'ext4','xfs','btrfs'}:
        raise RuntimeError('TPU-local disk required')
    os.environ.update(JAX_PLATFORMS='cpu', ENABLE_DISTRIBUTED_INIT='0', TOKENIZERS_PARALLELISM='false')
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    token = Path('/home/rebecca/.cache/huggingface/token').read_text().strip()
    repo='dureduck/PostTraining9.8k';revision='e714a7fec65d4548650cffe42fc5177fd266684f'
    filename='train-00000-of-00001.parquet';expected='944e5d13bd07051965a23a40413f8f6ba1b13a80341ed1ce5505e5389806b469'
    info=HfApi().dataset_info(repo,revision=revision,token=token,files_metadata=True)
    remote=next(x for x in info.siblings if x.rfilename==filename)
    if info.sha!=revision or remote.lfs.sha256!=expected:
        raise RuntimeError('dataset metadata identity mismatch')
    path=Path(hf_hub_download(repo,filename,repo_type='dataset',revision=revision,token=token,local_dir=root))
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise RuntimeError('dataset payload identity mismatch')
    table=pq.read_table(path)
    if table.num_rows!=9888 or not {'id','dataset','problem','reference_answer'}<=set(table.column_names):
        raise RuntimeError('unexpected 9.8k schema: '+repr(table.column_names))
    tokenizer_root=Path('/home/rebecca/posttraining8k-rlvr-bootstrap-eb5146e76b5d63f3777fc6addf7cf8bfbcf544b2670211c00f4c20c4cbfef723-0/tokenizer')
    tokenizer=AutoTokenizer.from_pretrained(tokenizer_root,local_files_only=True,trust_remote_code=False,padding_side='left')
    rows=table.select(['id','dataset','problem','reference_answer']).to_pylist()
    lengths=[]
    for row in rows:
        prompt=tokenizer.apply_chat_template([{'role':'system','content':'Solve the mathematics problem carefully. Show your reasoning, then put only the final answer in \\boxed{...} at the end.'},{'role':'user','content':str(row['problem'])}],tokenize=False,add_generation_prompt=True)
        lengths.append(len(tokenizer(prompt,add_special_tokens=False)['input_ids']))
    print(json.dumps(dict(status='MEASURED',zone=zone,dataset_id=repo,dataset_revision=revision,train_sha256=expected,rows=len(rows),columns=table.column_names,dataset_counts=dict(Counter(x['dataset'] for x in rows)),prompt_length_min=min(lengths),prompt_length_max=max(lengths),tokenizer_id='allenai/Olmo-3-7B-Think-SFT',tokenizer_revision='6ff857587e040d6d523a3d5f3a56e918f5401d66',empty_answers=sum(not str(x['reference_answer'] or '').strip() for x in rows)),sort_keys=True))

if __name__=='__main__':
    main()
