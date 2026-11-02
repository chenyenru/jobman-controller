import json,hashlib,re,difflib,sys
import datasets
from datasets.distributed import split_dataset_by_node
from huggingface_hub import hf_hub_download
import pyarrow as pa, pyarrow.parquet as pq
print('datasets',datasets.__version__)
SRC='/home/rebecca/gsm8k-distilled-6144-20260916/gemma/data/train.jsonl'
assert hashlib.sha256(open(SRC,'rb').read()).hexdigest()=='51cefb46cf9f3ceee0fa23ad7e5cfd9ba0dd0a23b9b6fefd1e97607c94a02ef9'
OUT='/home/rebecca/grpo-gsm8k-20260912/sft-cot6144-rlvr-beta0-20261003/data'
rows=[json.loads(l) for l in open(SRC)]
ds=datasets.load_dataset('json',data_files=SRC,split='train',streaming=True)
print('n_shards',ds.n_shards)
sh=ds.shuffle(seed=42,buffer_size=7456)
glob=[r['question'] for r in sh]
assert len(glob)==7456 and glob==[r['question'] for r in sh]
hosts=[[r['question'] for r in split_dataset_by_node(sh,world_size=4,rank=k)] for k in range(4)]
print('host lens',[len(h) for h in hosts])
def seen(step):
    s=[]
    for h in hosts: s+=h[:8*step]
    return s
for k in (80,160): assert sorted(seen(k))==sorted(glob[:32*k]),k
order=[]
for m in range(7456//16):
    for h in range(4): order+=hosts[h][4*m:4*m+4]
norm=lambda s:re.sub(r'\s+',' ',s).strip()
p=hf_hub_download('openai/gsm8k','main/train-00000-of-00001.parquet',repo_type='dataset',token=False)
tr=pq.read_table(p).to_pylist()
idx={norm(r['question']):i for i,r in enumerate(tr)}
sftset=set(norm(r['question']) for r in rows)
unmatched_sft=[q for q in sftset if q not in idx]
missing=[i for i,r in enumerate(tr) if norm(r['question']) not in sftset]
fuzzy={}
for q in unmatched_sft:
    best=max(missing,key=lambda i:difflib.SequenceMatcher(None,q,norm(tr[i]['question'])).ratio())
    fuzzy[q]=(best,round(difflib.SequenceMatcher(None,q,norm(tr[best]['question'])).ratio(),3))
print('unmatched sft',len(unmatched_sft),'train not exact in sft',len(missing))
for q,(i,r) in fuzzy.items(): print(' fuzzy',r,i,'|',q[:60],'|',norm(tr[i]['question'])[:60])
def train_index(q):
    q=norm(q)
    if q in idx: return idx[q]
    i,r=fuzzy[q]; return i if r>=0.9 else None
matched={fz[0] for fz in fuzzy.values() if fz[1]>=0.9}
never=[i for i in missing if i not in matched]
print('gsm8k train rows never in SFT:',len(never))
json.dump([dict(position=n+1,optimizer_step=n//32+1,question_sha256=hashlib.sha256(q.encode()).hexdigest(),gsm8k_train_index=train_index(q)) for n,q in enumerate(order)],open(OUT+'/consumed_order.json','w'))
summary={}
for k in (80,160):
    seen_idx={train_index(q) for q in order[:32*k]}-{None}
    keep=[i for i in range(len(tr)) if i not in seen_idx]
    t=pa.table({'question':[tr[i]['question'] for i in keep],'answer':[tr[i]['answer'] for i in keep],'gsm8k_train_index':keep})
    f=f'{OUT}/unseen_step{k}.parquet';pq.write_table(t,f)
    summary[k]=dict(seen_records=32*k,seen_unique_gsm8k=len(seen_idx),unseen_rows=len(keep),never_in_sft_included=len(never),sha256=hashlib.sha256(open(f,'rb').read()).hexdigest())
summary['never_in_sft']=never;summary['fuzzy']={q[:80]:v for q,v in fuzzy.items()}
summary['method']='datasets 5.0.1 streaming json + IterableDataset.shuffle(seed=42, buffer_size=7456) (run_train.py full-buffer patch); MaxText cc79eb8 HFDataSource split_dataset_by_node(world_size=4) per host, 4 rows/microbatch/host, 2 microbatches/step (v6e-16, 4 processes in every placement per same-topology-validation.json); seen(step k) == first 32k rows of the shuffled stream (asserted). Resume replays the iterator (resume_guard.install_data_resume), so restores do not change order.'
json.dump(summary,open(OUT+'/summary.json','w'),indent=1)
print(json.dumps({k:v for k,v in summary.items() if k in (80,160)},indent=1))
