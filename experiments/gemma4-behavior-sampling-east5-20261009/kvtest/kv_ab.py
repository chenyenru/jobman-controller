"""KV-cache batch-sharding A/B for the behavior-sampling eval on a whole v6e-32 (one process group, 8 hosts).

Run on every host at once: kv_ab.py VARIANT OUTDIR, VARIANT in {base, sharded}. Same config as worker.py except
max_target_length (2048, so the unsharded cache fits at batch 16) and, for 'sharded', the logical rule
cache_batch -> ['data','fsdp','fsdp_transpose','expert'] (the decode_batch rule). 16 GSM8K subset prompts, greedy, 256 new
tokens through behavior_sampling.Runner; 'base' runs twice (A, A2) for the run-to-run noise floor. Process 0 writes the
tokens/log-probs and HBM use to OUTDIR/VARIANT.json.
"""
import json, sys, time
T0 = time.time()
def log(*a):print(f'KV_AB t={time.time()-T0:.0f}s', *a, flush=True)
from pathlib import Path
import numpy as np
variant, outdir = sys.argv[1], Path(sys.argv[2])
assert variant in ('base', 'sharded')
RT = Path('/home/rebecca/gemma4-cot6144-eval-runtime'); D = Path('/home/rebecca/gemma4-cot6144-eval-20260919'); H = Path(__file__).parent
sys.path.insert(0, str(RT / 'maxtext/src')); sys.path.insert(0, str(H))
import jax
from transformers import AutoTokenizer
from maxtext import pyconfig
from maxtext.inference.offline_engine import OfflineEngine, InputData
import behavior_sampling as BS
assert jax.process_count() == 8 and jax.device_count() == 32, (jax.process_count(), jax.device_count())
src = json.loads((H / 'sft80.json').read_text())
PREFILL, TARGET, NEW = 1024, 2048, 256
overrides = ['model_name=gemma4-26b', 'use_multimodal=false', 'scan_layers=false', f'tokenizer_path={D}/tokenizer',
             f"load_parameters_path={src['load_parameters_path']}", 'attention=dot_product', 'sparse_matmul=true', 'megablox=true',
             'dtype=bfloat16', 'weight_dtype=bfloat16', 'ici_fsdp_parallelism=4', 'ici_expert_parallelism=4', 'ici_tensor_parallelism=2',
             'allow_split_physical_axes=true', 'num_vocab_tiling=16', 'per_device_batch_size=0.5', 'skip_jax_distributed_system=true',
             f'max_prefill_predict_length={PREFILL}', f'max_target_length={TARGET}', 'decode_sampling_strategy=greedy',
             'return_log_prob=true', 'async_checkpointing=false', 'quantize_kvcache=false'] + list(src.get('restore_overrides') or [])
if variant == 'sharded':
  overrides.append("logical_axis_rules=[['cache_batch',['data','fsdp','fsdp_transpose','expert']]]")
log('config');cfg = pyconfig.initialize(['kv_ab.py', str(RT / 'maxtext/src/maxtext/configs/base.yml'), *overrides])
rule = [r for r in cfg.logical_axis_rules if r[0] == 'cache_batch']
tok = AutoTokenizer.from_pretrained(D / 'tokenizer', local_files_only=True); tok.chat_template = (D / 'chat_template.jinja').read_text()
stops = sorted({int(tok.eos_token_id), int(tok.convert_tokens_to_ids('<turn|>'))})
engine = OfflineEngine(cfg, enable_batch_prefill=False, tokenizer=tok, eos_ids=stops)
runner = BS.Runner(engine, 1.0, stops); assert runner.batch == 16, runner.batch
def hbm():
  st = [d.memory_stats() or {} for d in jax.local_devices()]
  return dict(bytes_in_use=max(s.get('bytes_in_use', 0) for s in st), peak=max(s.get('peak_bytes_in_use', 0) for s in st), limit=min(s.get('bytes_limit', 0) or 1 << 62 for s in st))
after_init = hbm(); log('engine ready', json.dumps(after_init))
rows = json.loads((D / 'gsm8k.json').read_text()); subset = json.loads((H / 'subset.json').read_text())['gsm8k']['indices'][:16]
ids = [tok(tok.apply_chat_template([dict(role='user', content=rows[i]['question'])], tokenize=False, add_generation_prompt=True), add_special_tokens=False)['input_ids'] for i in subset]
data = engine.prepare_data([InputData(id=f'{q}:0', tokens=np.asarray(t, dtype=np.int32), true_length=len(t)) for q, t in zip(subset, ids)])
items = [dict(id=d.id, tokens=d.tokens, true_length=d.true_length, seed=0, uid=100000 + int(d.id.split(':')[0])) for d in data]
runs = {}
for name in (['A', 'A2'] if variant == 'base' else ['B']):
  runner.reset_state(); t0 = time.time(); log('run', name, 'start')
  r = runner.run(items, mode='greedy', stats_on=True, max_new=NEW)
  log('run', name, 'done', f'{time.time()-t0:.0f}s')
  runs[name] = dict(seconds=time.time() - t0, out={k: dict(tokens=[int(x) for x in v['tokens']], logprob=[float(x) for x in v['logprob']]) for k, v in r.items()})
  if jax.process_index() == 0:  # write after every run so a reclaimed slice keeps what finished
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f'{variant}.json').write_text(json.dumps(dict(variant=variant, cache_batch_rule=rule, after_init=after_init, after_runs=hbm(), runs=runs)))
if jax.process_index() == 0:
  outdir.mkdir(parents=True, exist_ok=True)
  (outdir / f'{variant}.json').write_text(json.dumps(dict(variant=variant, cache_batch_rule=rule, after_init=after_init, after_runs=hbm(), runs=runs)))
print('KV_AB_DONE', variant, json.dumps(after_init), flush=True)
