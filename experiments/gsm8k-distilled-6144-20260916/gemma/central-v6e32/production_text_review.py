"""Pre-production greedy text diagnostic with a bounded explicit review gate.

This helper does not start training, score a benchmark, or authorize itself.
"""
import hashlib,json,time
from pathlib import Path

def run(trainer, config, mesh, root):
 import jax
 import jax.numpy as jnp
 import numpy as np
 from flax import nnx
 from flax.linen import partitioning
 from transformers import AutoTokenizer
 root=Path(root)
 tokenizer=AutoTokenizer.from_pretrained(root/'data/tokenizer',local_files_only=True)
 tokenizer.chat_template=(root/'chat_template.jinja').read_text()
 messages=[{'role':'user','content':'What is 2 + 3? Explain briefly, then give the answer.'}]
 prompt=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
 prompt_ids=tokenizer.encode(prompt,add_special_tokens=False)
 length=256;budget=64;batch=16
 if not 0<len(prompt_ids)<=length-budget:raise ValueError('Diagnostic prompt outside fixed context')
 eos={int(tokenizer.eos_token_id)}
 turn=tokenizer.convert_tokens_to_ids('<end_of_turn>')
 if turn is not None and turn!=tokenizer.unk_token_id:eos.add(int(turn))
 protocol=dict(kind='generated-text-sanity-check-not-benchmark',checkpoint_step=int(trainer.train_steps),
  checkpoint_dir=config.checkpoint_dir,prompt=prompt,prompt_token_ids=prompt_ids,
  chat_template_sha256=hashlib.sha256((root/'chat_template.jinja').read_bytes()).hexdigest(),
  max_new_tokens=budget,total_context=length,decoding='greedy argmax',samples=1,
  repeated_batch_size=batch,device_count=jax.device_count(),process_count=jax.process_count(),
  eos_ids=sorted(eos),seed=None,compute_dtype=str(config.dtype),weight_dtype=str(config.weight_dtype),
  kv_cache='none; full causal forward',metric='manual readable-text/prompt/slicing/stop review; no accuracy score',
  backend_revision=json.loads((root/'recipe.json').read_text())['maxtext_revision'])
 raw=json.dumps(protocol,sort_keys=True).encode();(root/'text-diagnostic-protocol.json').write_bytes(raw)
 replicate=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec())
 @nnx.jit
 def next_token(model,tokens,positions,segments,index):
  logits=model(decoder_input_tokens=tokens,decoder_positions=positions,decoder_segment_ids=segments,enable_dropout=False)
  nnx.pop(model,nnx.Intermediate)
  selected=jnp.take(logits,index,axis=1)
  ids=jnp.argmax(selected,axis=-1).astype(jnp.int32)
  return jax.lax.with_sharding_constraint(ids,replicate),jnp.all(jnp.isfinite(selected))
 tokens=np.full((batch,length),tokenizer.pad_token_id or 0,dtype=np.int32)
 tokens[:,:len(prompt_ids)]=prompt_ids
 positions=jax.device_put(np.broadcast_to(np.arange(length,dtype=np.int32),(batch,length)),replicate)
 generated=[];stopped=False
 with jax.set_mesh(mesh),partitioning.axis_rules(config.logical_axis_rules):
  for offset in range(budget):
   count=len(prompt_ids)+offset
   segments=np.zeros((batch,length),dtype=np.int32);segments[:,:count]=1
   ids,finite=next_token(trainer.model,jax.device_put(tokens,replicate),positions,jax.device_put(segments,replicate),jnp.array(count-1,dtype=jnp.int32))
   ids=np.asarray(jax.device_get(ids));assert bool(jax.device_get(finite)),'Nonfinite generation logits'
   if not np.all(ids==ids[0]):raise ValueError('Replicated prompt gives inconsistent greedy tokens')
   token=int(ids[0]);generated.append(token);tokens[:,count]=token
   if token in eos:stopped=True;break
 text=tokenizer.decode(generated,skip_special_tokens=False)
 result=dict(protocol_sha256=hashlib.sha256(raw).hexdigest(),protocol=protocol,completion_token_ids=generated,
  completion_text=text,stopped_on_eos=stopped,truncated=not stopped and len(generated)==budget,
  observed_at=time.time(),state='AWAITING_CONTROLLER_TEXT_REVIEW')
 canonical=json.dumps({k:v for k,v in result.items() if k!='observed_at'},sort_keys=True).encode()
 result['review_sha256']=hashlib.sha256(canonical).hexdigest()
 (root/'text-diagnostic-result.json').write_text(json.dumps(result,indent=2)+'\n')
 print('phase=awaiting-text-review sha256='+result['review_sha256'],flush=True)
 # No training can begin until the exact actual output has been reviewed.
 deadline=time.monotonic()+900;approval=root/'text-diagnostic-approved.json'
 while time.monotonic()<deadline:
  if approval.exists():
   review=json.loads(approval.read_text())
   if review.get('review_sha256')!=result['review_sha256'] or review.get('passed') is not True:
    raise ValueError('Text review is missing or belongs to another output')
   from jax.experimental import multihost_utils
   multihost_utils.sync_global_devices('sft-production-text-reviewed')
   return result
  time.sleep(5)
 raise TimeoutError('Text review deadline expired; production was not started')
