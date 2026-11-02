from common import *
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from maxtext.configs import pyconfig, types
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
p=config();assert p['sampling']['n']*p['training']['requests_per_problem']==16
assert p['training']['global_batch']==8*16==128
assert 128%p['training']['microbatch']==0
assert p['trainer']['ici_tensor_parallelism']==8 and p['trainer']['ici_fsdp_parallelism']==1
# Microbatch1 is legal because all eight devices shard model dimensions; no batch-axis sharding.
assert p['trainer']['ici_data_parallelism']==1
assert p['sampling']['max_tokens']==8192 and p['sampling']['temperature']==p['sampling']['top_p']==1
args=['',str(Path(MAXTEXT_CONFIGS_DIR)/'base.yml')]+[f'{k}={str(v).lower() if isinstance(v,bool) else v}' for k,v in p['trainer'].items()]+['load_parameters_path='+str(BASE/'checkpoint/0/items')]
c=pyconfig.initialize(args,config_class=types.RLConfig)
save(R/'resolved-config-cpu.json',c.model_dump() if hasattr(c,'model_dump') else vars(c))
tok=AutoTokenizer.from_pretrained(BASE/'model',local_files_only=True);tok.chat_template=(BASE/'chat-template.jinja').read_text()
rows=pq.read_table(BASE/'data/data/train-00000-of-00001.parquet').to_pylist()
prompts=[tok.apply_chat_template([{'role':'user','content':r['messages'][0]['content'].strip()}],tokenize=False,add_generation_prompt=True) for r in rows]
ids=tok(prompts,add_special_tokens=False)['input_ids']
assert all(isinstance(t,int) for seq in ids for t in seq)
lengths=list(map(len,ids))
assert len(rows)==10000 and max(lengths)<=2048 and tok.eos_token_id==151643
save(R/'validation.json',dict(phase='CPU_CONFIG_VALIDATED',rows=len(rows),max_prompt_tokens=max(lengths),protocol_hash=p['protocol_hash'],unverified=['TPU memory fit','native learner forward/backward','checkpoint roundtrip','post-update generation']))
print('Resolved config and all dataset prompts validated')
