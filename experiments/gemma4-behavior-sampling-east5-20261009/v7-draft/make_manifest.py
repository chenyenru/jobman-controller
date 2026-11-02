"""Write sources/*.json, manifest/subset.json and the versioned protocol manifest (run once at registration; create-once).

Run with a Python that has numpy (used: /home/rebecca/.venvs/qwen3vl-eval/bin/python, numpy 2.2.6).
Refuses to overwrite an existing manifest version: a protocol change needs a new version file.
"""
import hashlib,json,sys
from pathlib import Path
import numpy as np
P=Path(__file__).parent;D=Path('/home/rebecca/gemma4-cot6144-eval-20260919');M=Path('/home/rebecca/gsm8k-distilled-6144-20260916/sft-runtime-sources/maxtext/src/maxtext')
VERSION=sys.argv[1] if len(sys.argv)>1 else 'v1'
SEED=20261009
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canonical(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def write_once(p,text):
 p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():
  assert p.read_text()==text,('refusing to change existing',p);return
 p.write_text(text)

# ---- subset ----
gsm=json.loads((D/'gsm8k.json').read_text());math=json.loads((D/'math500.json').read_text())
rng=np.random.default_rng(SEED);g_draw=[int(x) for x in rng.choice(len(gsm),200,replace=False)]
levels=sorted({r['level'] for r in math});counts={l:sum(r['level']==l for r in math) for l in levels}
raw={l:200*counts[l]/len(math) for l in levels};alloc={l:int(round(raw[l])) for l in levels}
while sum(alloc.values())!=200:  # fix the total by largest remainder (not needed for these counts: 17+36+42+51+54=200)
 diff=200-sum(alloc.values());order=sorted(levels,key=lambda l:(raw[l]-alloc[l])*(1 if diff>0 else -1),reverse=True);alloc[order[0]]+=1 if diff>0 else -1
rng=np.random.default_rng(SEED);m_draw={}
for l in levels:
 pool=[r['index'] for r in math if r['level']==l];m_draw[l]=[int(x) for x in rng.choice(pool,alloc[l],replace=False)]
subset=dict(seed=SEED,numpy_version=np.__version__,
 gsm8k=dict(dataset='openai/gsm8k main test (normalized gsm8k.json)',normalized_sha256=sha(D/'gsm8k.json'),population=len(gsm),method='numpy.random.default_rng(20261009).choice(1319, 200, replace=False); evaluation order = sorted indices',draw_order=g_draw,indices=sorted(g_draw)),
 math500=dict(dataset='HuggingFaceH4/MATH-500 test (normalized math500.json)',normalized_sha256=sha(D/'math500.json'),population=len(math),method='stratified by level, n_level=round(200*count/500) (largest-remainder fix to 200); a fresh numpy.random.default_rng(20261009); levels ascending, rng.choice(level indices in file order, n_level, replace=False); evaluation order = sorted indices',level_counts={str(l):counts[l] for l in levels},allocation={str(l):alloc[l] for l in levels},draw_order={str(l):v for l,v in m_draw.items()},indices=sorted(i for v in m_draw.values() for i in v)))
assert len(set(subset['gsm8k']['indices']))==200 and len(set(subset['math500']['indices']))==200
write_once(P/'manifest'/'subset.json',json.dumps(subset,indent=1)+'\n')

# ---- checkpoint sources (exact-object metadata reads 2026-10-09; no listings) ----
SRC={
 'sft80':dict(label='SFT step 80 (synthetic CoT6144 SFT)',load_parameters_path='gs://rebecca_east5/afterpretraining/grpo-gsm8k/sft-cot6144-inputs/0176ec98ab635ed68c3b7aab97950955fcecbc0c/checkpoints/80/model_params',
   provenance=dict(repo='dureduck/gemma4-26b-a4b-gsm8k-synthetic-cot6144-sft-20260916',tag='checkpoint-80',revision='0176ec98ab635ed68c3b7aab97950955fcecbc0c',step=80,stage_receipt='gs://rebecca_east5/afterpretraining/grpo-gsm8k/sft-cot6144-inputs/0176ec98ab635ed68c3b7aab97950955fcecbc0c/checkpoints/80/stage-receipt.json',stage_receipt_generation=1790997348228668,files=106,bytes=39387669883,publication_manifest_sha256='42d2d5fe60a8225a983edde31238df419c9a52459e0cb84e92c1c791531d8dbd',staging='HF public revision staged on an east5 TPU host, sha256 per file (grpo-gsm8k-20260912/sft-cot6144-rlvr-beta0-20261003/README.md)'),
   metadata_object=dict(name='model_params/_METADATA',generation=1790997335040963,md5='QaHdZ6ICrb+z513Tk+cLGQ=='),format=dict(use_ocdbt=True,use_zarr3=True,tree='nnx model_params (decoder/..../value)'),checkpoint_tree_prefix=None,restore_overrides=[],
   restore_evidence='loaded as init by the SFT80-RLVR runs (gemma4-26b-a4b-gsm8k-sft80-rlvr-beta0-20261003), which made optimizer progress; same files as the HF copy evaluated in gemma4-eval-minishards-20260919 (step 80)'),
 'rl153':dict(label='SFT80 -> RLVR (beta 0) step 153',load_parameters_path='gs://rebecca_east5/afterpretraining/grpo-gsm8k/gemma4-sft80-rlvr-beta0-v5p64-20261004-r1/gemma4-sft80-rlvr-beta0-v5p64-20261004-r1/checkpoints/actor/153/model_params',
   provenance=json.loads((P/'sources'/'rl153-original.json').read_text()),metadata_object=dict(name='model_params/_METADATA',generation=1791108852379374,md5='z5k1XhWX++fpx5M7fedTnA=='),format=dict(use_ocdbt=True,use_zarr3=True,tree="nnx, nested under 'base'"),checkpoint_tree_prefix='base',restore_overrides=[],
   restore_evidence='evaluated greedily by gemma4-sft80-rlvr-step153-eval-20261004 (same loader, same layout)'),
 'base':dict(label='Base google/gemma-4-26B-A4B (step 0)',load_parameters_path='gs://rebecca_east5/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-v5p16-a2/0/items',
   provenance=dict(model='google/gemma-4-26B-A4B',revision='24548b62aa021d562695c04aaf7758a1ea47990b',checkpoint_step=0,used_by=['gemma-eval-rescore-v2-20260916','grpo-gsm8k base-start runs (regional_plan.py BASES us-east5)']),
   metadata_object=dict(name='items/_METADATA',generation=1789173536509555,md5='rtbEzAdXxp4nlXhR0nYI6w=='),checkpoint_metadata_generation=1789173537506961,
   format=dict(use_ocdbt=True,use_zarr3=True,tree="linen params/params (+ step, opt_state skipped)",note="items/_METADATA ends with use_ocdbt=true, use_zarr3=true and items/manifest.ocdbt exists. The worker's STEP==0 override (ocdbt=false, zarr3=false) in the older evals was for the europe-west4 eager copy and is NOT applied to this copy."),
   checkpoint_tree_prefix=None,restore_overrides=[],restore_evidence='loaded as init by the us-east5 base-start GRPO runs; never yet loaded by this OfflineEngine eval runtime'),
 'sft160':dict(label='SFT step 160 (synthetic CoT6144 SFT)',load_parameters_path='gs://rebecca_east5/afterpretraining/grpo-gsm8k/sft-cot6144-inputs/72b412f36ac43db65278b7c3662fcf400f97fc72/checkpoints/160/model_params',
   provenance=dict(repo='dureduck/gemma4-26b-a4b-gsm8k-synthetic-cot6144-sft-20260916',tag='checkpoint-160',revision='72b412f36ac43db65278b7c3662fcf400f97fc72',step=160,stage_receipt='gs://rebecca_east5/afterpretraining/grpo-gsm8k/sft-cot6144-inputs/72b412f36ac43db65278b7c3662fcf400f97fc72/checkpoints/160/stage-receipt.json',stage_receipt_generation=1790997689541802,files=106,bytes=39386728115,publication_manifest_sha256='af95025538221554a1b55f3dd7098e7ae1871b9366d41a51d2754e4cdd3ddc57'),
   metadata_object=dict(name='model_params/_METADATA',generation=1790997665374027,md5='QaHdZ6ICrb+z513Tk+cLGQ=='),format=dict(use_ocdbt=True,use_zarr3=True,tree='nnx model_params'),checkpoint_tree_prefix=None,restore_overrides=[],
   restore_evidence='loaded as init by the SFT160-RLVR run, which completed 73 optimizer steps'),
}
for ck,v in SRC.items():
 v.update(checkpoint_label=ck,region='us-east5',bucket='rebecca_east5',bucket_location_verified='US-EAST5 (gcloud storage buckets describe, 2026-10-09)')
 write_once(P/'sources'/f'{ck}.json',json.dumps(v,indent=1)+'\n')
human=dict(checkpoint_label='human233',status='EXCLUDED: us-east5 copy absent',checkpoint='gs://rebecca_east5/afterpretraining/gemma4-26b-a4b-gsm8k-sft-step233-hfbridge-186f7e33/0/items',
 evidence='2026-10-09 exact-object metadata reads all 404: 0/_CHECKPOINT_METADATA, 0/items/_METADATA, 0/items/manifest.ocdbt, 0/items/_sharding, 0/items/checkpoint, 0/items/commit_success.txt, 0/items/params/_METADATA (no listing performed). The same path loaded fine for gemma4-eval-minishards-20260919 on 2026-09-22.',
 alternatives='needs a user decision: e.g. a region-local re-stage from the public HF MaxText publication dureduck/gemma4-26b-a4b-gsm8k-sft-step233-human-reference-maxtext@5c8205744aa17d8e522279a9d36694f2a287a15a (an HF download, not a publication), or drop human233.')
write_once(P/'sources'/'human233.json',json.dumps(human,indent=1)+'\n')

# ---- protocol manifest ----
step153_worker=Path('/home/rebecca/gemma4-sft80-rlvr-step153-eval-20261004/worker.py').read_text()
ref=json.loads((P/'reference'/'gsm8k'/'protocol.json').read_text())
manifest=dict(schema='gemma4-behavior-sampling-protocol',version=VERSION,experiment='gemma4-behavior-sampling-east5-20261009',
 request=dict(date='2026-10-09',text='set up the us-east5 run as a queued Jobman experiment, saving per-token entropy and stop-token probability plus 8 samples per question at temperature 1 on a 200+200 subset of GSM8K and MATH-500',goal='per-question behavioral metrics on base and SFT checkpoints that predict performance'),
 checkpoints={ck:dict(order=i,label=SRC[ck]['label'],load_parameters_path=SRC[ck]['load_parameters_path'],metadata_object=SRC[ck]['metadata_object'],checkpoint_tree_prefix=SRC[ck]['checkpoint_tree_prefix'],source_sha256=sha(P/'sources'/f'{ck}.json'),
   dataset_keys=(['gsm8k','math500','gsm8k_rl','math500_rl'] if ck=='rl153' else ['gsm8k','math500'])) for i,ck in enumerate(['sft80','rl153','base','sft160'])},
 excluded_checkpoints={'human233':human['status']},
 data=dict(gsm8k=json.loads((D/'gsm8k-source.json').read_text()),math500=json.loads((D/'math500-source.json').read_text())),
 subset=dict(path='manifest/subset.json',sha256=sha(P/'manifest'/'subset.json'),gsm8k=200,math500=200,seed=SEED,math500_allocation=subset['math500']['allocation'],
   gsm8k_indices_sha256=canonical(subset['gsm8k']['indices']),math500_indices_sha256=canonical(subset['math500']['indices'])),
 prompt=dict(shots=0,chat_template='SFT chat template (gsm8k-distilled-6144-20260916/gemma/europe-v6e16-production/chat_template.jinja)',chat_template_sha256=sha(Path('/home/rebecca/gsm8k-distilled-6144-20260916/gemma/europe-v6e16-production/chat_template.jinja')),
   gsm8k='bare question as sole user message, add_generation_prompt=True, no system message',math500_standard_suffix='\nPlease reason step by step, and put your final answer within \\boxed{}.',
   math500='question + math500_standard_suffix as sole user message',rl_variant_keys='gsm8k_rl / math500_rl (LABELED VARIANT, rl153 only): rl_system_prompt + blank line + question as sole user message, no boxed suffix',
   rl_system_prompt='You are given a math problem. Solve it carefully. Put your reasoning between <reasoning> and </reasoning>. Then put only the final numerical answer between <answer> and </answer>.',
   thinking_mode='native SFT chat template; no extra thinking prefix',identical_to='gemma4-sft80-rlvr-step153-eval-20261004 keys gsm8k/math500/gsm8k_rl/math500_rl'),
 decoding=dict(samples_per_question=8,sample_seeds=list(range(8)),temperature=1.0,top_k=None,top_p=None,distribution='full softmax(logits/T) over the 262,144-token vocabulary',
   sampling_key='jax.random.fold_in(jax.random.fold_in(PRNGKey(seed), uid), t); uid = {gsm8k:1, math500:2}*100000 + dataset index (shared by the RL variant and across checkpoints: common random numbers); t = completion token index (0 = token sampled at prefill)',
   implementation='behavior_sampling.py v6 (verification reset zeroes the decode state leaf by leaf in place, single-device leaves reset as replicated; v5 03c52bcb failed on an uncommitted single-device leaf; v3 f5f02cd8 OOMed re-allocating it at batch 32, v4 45920d99 failed on mixed leaf device sets; neither produced a shard) = (v2 + fresh decode state per verification run and an exact per-step token/log-prob check; v2 manifest 13ee05ac... failed the run-level greedy A/B with identical forward executables, because greedy logits depend on what other decode slots hold): v2 design: the forward programs are the unmodified MaxEngine prefill+insert / generate calls (greedy), identical executables with the patch on or off; a separate small program then replaces decode_state tokens with the categorical draw from decode_state logits (the logits the forward step produced) and computes logprob/entropy/stop-prob. v1 (manifest v1, hash 00c1404f...) computed the statistics inside the decode program and failed the greedy A/B on its first attempt (no shard was produced). See behavior_sampling.py docstring for why the engine weighted path is not used (OfflineEngine reuses one fixed PRNG key for every step and every prefill)',
   max_new_tokens=6144,max_prefill_tokens=2048,max_context=8192,stop_token_ids=[1,106],stop_tokens=['<eos>','<turn|>'],completion='tokens before the first stop token; finish_reason stop|length'),
 per_token_arrays=dict(alignment='aligned with completion_token_ids (stop token excluded; its values are in rows[].terminal)',token_ids='int32',logprob='float32, log softmax(logits) of the chosen token (T=1)',entropy='float16, -sum p log p of softmax(logits) at T=1, computed in fp32',
   stop_prob='float16, p(1)+p(106) of softmax(logits) at T=1, computed in fp32 (fp16 underflows below ~6e-8)',source='the same fp32 logits the token is sampled from'),
 scoring=dict(gsm8k='numeric exact match; extraction: #### then numeric boxed answer then last number',math500='Math-Verify 0.9.0 LatexExtractionConfig + ExprExtractionConfig; no_fallback; first_match; mathematical equivalence',
   gsm8k_rl='numeric exact match; extraction: #### then numeric boxed answer then last number (as the step-153 eval)',
   math500_rl='RL-prompt variant: if an <answer>...</answer> block is present, its last block is scored as $\\boxed{content}$, else the full text; then Math-Verify as math500',
   scorer_sha256=sha(Path('/home/rebecca/gemma4-math-transfer-20260915/scoring_worker.py')),scoring_versions=json.loads(Path('/home/rebecca/gemma4-math-transfer-20260915/scoring-versions.json').read_text()),unchanged_from='gemma4-sft80-rlvr-step153-eval-20261004 (worker sha256 '+hashlib.sha256(step153_worker.encode()).hexdigest()+')'),
 engine=dict(name='MaxText OfflineEngine',maxtext_revision='cc79eb8b0172849875f9dd767946113dc9c40d28',cache_fix='gemma4-cot6144-eval-20260919/cache-fix attentions.py + attention_op.py',precision='bfloat16 weights/compute/KV cache; logits cast to fp32',
   multihost='synchronous scheduling (all hosts make identical prefill/decode decisions), as the step-153 eval',versions=ref['versions'],
   layouts={'v5p-16':'8 dev, ep4 tp2 fsdp1; per_device_batch_size ladder 4,3,2,1 (user 2026-10-09: increase if memory allows) -> decode batch 32/24/16/8, shard = batch/8 questions; steps down on RESOURCE_EXHAUSTED or peak HBM > 85% after the first shard','v5p-32':'16 dev, ep4 tp2 fsdp2, pdbs 1, batch 16, 4 questions/shard','v5p-64':'32 dev, ep4 tp2 fsdp4, pdbs 1, batch 32, 8 questions/shard','v6e-8':'8 dev, ep4 tp2 fsdp1, pdbs 1, batch 8, 2 questions/shard','v6e-16':'16 dev, ep4 tp2 fsdp2, pdbs 0.5, batch 8, 2 questions/shard (unvalidated)','v6e-32':'32 dev (all 8 hosts, one process group), ep4 tp2 fsdp4, pdbs 0.5, batch 16, 4 questions/shard; KV cache batch axis sharded (cache_batch_sharded, v7)'},
   cache_batch_sharded='v7 (user 2026-10-10): only on v6e-32, worker adds logical rule cache_batch -> [data,fsdp,fsdp_transpose,expert] (the decode_batch rule); base.yml leaves cache_batch unsharded, so a whole v6e-32 needs ~45 GB KV per chip at batch 16. Per-sequence math is unchanged; A/B on a v6e-32 (kvtest/RESULTS.md) compared greedy tokens/log-probs with and without it',
   layout_note='samples are keyed by (seed, question, position), not by slot, so they do not depend on batch slot or topology; the logits themselves vary slightly with what other slots hold (measured up to ~0.1 nats on greedy runs), so samples are distributionally exact but not bitwise reproducible across batch compositions'),
 code=dict(worker_sha256=sha(P/'worker.py'),behavior_sampling_sha256=sha(P/'behavior_sampling.py'),attention_sha256=ref['attention_sha256'],attention_op_sha256=ref['attention_op_sha256'],engine_sha256=ref['engine_sha256'],maxengine_sha256=ref['maxengine_sha256'],
   inference_utils_sha256=sha(M/'inference'/'inference_utils.py'),prefill_packing_sha256=sha(M/'input_pipeline'/'packing'/'prefill_packing.py')),
 storage=dict(bucket='rebecca_east5 (US-EAST5)',prefix='afterpretraining/evaluations/gemma4-behavior-sampling-east5-20261009/<manifest_hash[:16]>/shards/<ckpt>/<key>/q<start>/<lease>-<sha256>.npz',write='create-once (if_generation_match=0), one object per shard',huggingface='never'),
 wandb=dict(entity='yec01764',project='gemma4-behavior-sampling',run_name='behavior-<ckpt>-<accelerator>-<session>'))
text=json.dumps(manifest,indent=1,sort_keys=True)+'\n'
out=P/'manifest'/f'protocol-{VERSION}.json';write_once(out,text)
h=canonical(json.loads(out.read_text()));write_once(P/'manifest'/f'protocol-{VERSION}.sha256',h+'\n')
print(VERSION,h,'subset',sha(P/'manifest'/'subset.json'))
