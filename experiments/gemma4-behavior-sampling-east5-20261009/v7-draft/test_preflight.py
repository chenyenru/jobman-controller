"""Registration preflight for gemma4-behavior-sampling-east5-20261009 (run: python -m pytest -q test_preflight.py).

Checks every required file, the versioned protocol manifest and its hashes, the subset file, that every scheduled checkpoint
source is region-local to us-east5 (bucket location read once at registration and recorded), and the controller scope.
No network access: the checkpoint objects were verified by exact metadata reads at registration (see sources/*.json).
"""
import hashlib,json,py_compile
from pathlib import Path
P=Path(__file__).parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canonical(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def manifest():
    v=(P/'manifest'/'current').read_text().strip();return v,json.loads((P/'manifest'/f'protocol-{v}.json').read_text())
CKPTS=['sft80','rl153','base','sft160']

def test_required_files():
    need=['controller.py','worker.py','behavior_sampling.py','remote_agent.py','east_stage.py','bootstrap_east.py','make_manifest.py','README.md',
          'manifest/current','manifest/subset.json','reference/gsm8k/protocol.json','reference/math500/protocol.json',
          *[f'sources/{c}.json' for c in CKPTS],'sources/human233.json',
          '/home/rebecca/controller/central-recovery-20260920/instance_retry.py',
          '/home/rebecca/gemma4-cot6144-eval-20260919/gsm8k.json','/home/rebecca/gemma4-cot6144-eval-20260919/math500.json',
          '/home/rebecca/gemma4-cot6144-eval-20260919/gsm8k-source.json','/home/rebecca/gemma4-cot6144-eval-20260919/math500-source.json',
          '/home/rebecca/gemma4-cot6144-eval-20260919/cache-fix/attentions.py','/home/rebecca/gemma4-cot6144-eval-20260919/cache-fix/attention_op.py',
          '/home/rebecca/gsm8k-distilled-6144-20260916/sft-runtime-sources/maxtext','/home/rebecca/gsm8k-distilled-6144-20260916/runtime-build-tools/bin/uv',
          '/home/rebecca/gsm8k-distilled-6144-20260916/gemma/data/tokenizer','/home/rebecca/gsm8k-distilled-6144-20260916/gemma/europe-v6e16-production/chat_template.jinja',
          '/home/rebecca/gsm8k-distilled-6144-20260916/gemma/europe-v6e16-production/tracked_entry.py','/home/rebecca/gsm8k-distilled-6144-20260916/gemma/install_interpreter.py',
          '/home/rebecca/gsm8k-distilled-6144-20260916/gemma/europe-v6e16-production/runtime-setup/bootstrap_runtime.py','/home/rebecca/gsm8k-distilled-6144-20260916/gemma/runtime-installed-provenance.json',
          '/home/rebecca/gsm8k-distilled-6144-20260916/gemma/runtime-source-review/prepared/sharding_utils.py',
          '/home/rebecca/ngu-section5-20260916/sync-grpo/replacement-staging/python-3.12.14.tar.gz',
          '/home/rebecca/gemma4-math-transfer-20260915/scoring_worker.py','/home/rebecca/gemma4-math-transfer-20260915/scoring-versions.json',
          '/home/rebecca/.ssh/google_compute_engine','/home/rebecca/.netrc']
    v,_=manifest();need.append(f'manifest/protocol-{v}.json');need.append(f'manifest/protocol-{v}.sha256')
    assert [n for n in need if not (P/n).exists()]==[]

def test_compiles():
    for f in ('controller.py','worker.py','behavior_sampling.py','remote_agent.py','east_stage.py','bootstrap_east.py','make_manifest.py'):py_compile.compile(str(P/f),doraise=True)

def test_manifest_hashes_and_code():
    v,m=manifest();h=(P/'manifest'/f'protocol-{v}.sha256').read_text().strip()
    assert canonical(m)==h and m['version']==v
    assert m['code']['worker_sha256']==sha(P/'worker.py'),'worker.py changed: write a new manifest version'
    assert m['code']['behavior_sampling_sha256']==sha(P/'behavior_sampling.py'),'behavior_sampling.py changed: write a new manifest version'
    M=Path('/home/rebecca/gsm8k-distilled-6144-20260916/sft-runtime-sources/maxtext/src/maxtext')
    assert sha(M/'inference/offline_engine.py')==m['code']['engine_sha256'] and sha(M/'inference/maxengine/maxengine.py')==m['code']['maxengine_sha256'] and sha(M/'inference/inference_utils.py')==m['code']['inference_utils_sha256']
    C=Path('/home/rebecca/gemma4-cot6144-eval-20260919/cache-fix')
    assert sha(C/'attentions.py')==m['code']['attention_sha256'] and sha(C/'attention_op.py')==m['code']['attention_op_sha256']
    assert m['prompt']['chat_template_sha256']==sha('/home/rebecca/gsm8k-distilled-6144-20260916/gemma/europe-v6e16-production/chat_template.jinja')
    assert m['decoding']['samples_per_question']==8 and m['decoding']['temperature']==1.0 and m['decoding']['top_k'] is None and m['decoding']['top_p'] is None
    assert m['decoding']['max_new_tokens']==6144 and m['decoding']['max_prefill_tokens']==2048 and m['decoding']['stop_token_ids']==[1,106]
    for k in ['gsm8k','math500']:
        s=json.loads(Path(f'/home/rebecca/gemma4-cot6144-eval-20260919/{k}-source.json').read_text())
        assert sha(f'/home/rebecca/gemma4-cot6144-eval-20260919/{k}.json')==s['normalized_sha256']==m['data'][k]['normalized_sha256']

def test_subset():
    _,m=manifest();s=json.loads((P/'manifest'/'subset.json').read_text())
    assert sha(P/'manifest'/'subset.json')==m['subset']['sha256'] and s['seed']==20261009
    g,h=s['gsm8k']['indices'],s['math500']['indices']
    assert len(g)==len(set(g))==200 and len(h)==len(set(h))==200 and g==sorted(g) and h==sorted(h) and max(g)<1319 and max(h)<500
    rows=json.loads(Path('/home/rebecca/gemma4-cot6144-eval-20260919/math500.json').read_text())
    from collections import Counter
    c=Counter(rows[i]['level'] for i in h);assert {str(k):v for k,v in c.items()}==s['math500']['allocation']=={'1':17,'2':36,'3':42,'4':51,'5':54}

def test_checkpoint_sources_region_local():
    _,m=manifest()
    for c in CKPTS:
        s=json.loads((P/'sources'/f'{c}.json').read_text())
        assert s['region']=='us-east5' and s['bucket']=='rebecca_east5' and s['bucket_location_verified'].startswith('US-EAST5')
        assert s['load_parameters_path'].startswith('gs://rebecca_east5/afterpretraining/') and s['metadata_object']['generation']>0
        assert m['checkpoints'][c]['load_parameters_path']==s['load_parameters_path'] and m['checkpoints'][c]['source_sha256']==sha(P/'sources'/f'{c}.json')
        assert s['restore_overrides']==[] and s['format']['use_ocdbt'] and s['format']['use_zarr3']
    assert json.loads((P/'sources'/'rl153.json').read_text())['checkpoint_tree_prefix']=='base'
    assert json.loads((P/'sources'/'human233.json').read_text())['status'].startswith('EXCLUDED')

def test_controller_scope():
    t=(P/'controller.py').read_text()
    assert "CKPTS=['sft80','rl153','base','sft160']" in t and "'rl153':['gsm8k','math500','gsm8k_rl','math500_rl']" in t
    assert "'v5p-16':('us-east5-a',2,4)" in t and "'v6e-8':('us-east5-b',1,8)" in t
    # v6e-32 excluded: whole-slice batch 16 OOMs; the 2026-10-10 two-half split failed init and preceded maintenance events.
    # v6e-32 only as one whole-slice group with the batch-sharded KV cache (manifest v7, user 2026-10-10)
    assert "CACHE_BATCH_SHARDED={'v6e-32'}" in t and "'v6e-32':0.5" in t
    assert 'human233' not in t.split('CKPT_KEYS=')[1].split('\n')[0]
    for f in ('controller.py','worker.py','remote_agent.py','behavior_sampling.py'):
        s=(P/f).read_text();assert 'huggingface_hub' not in s and 'hf_hub' not in s and 'gemma4-sft80-rlvr-step153-eval-20261004/shards' not in s,f
    r=(P/'remote_agent.py').read_text();assert "P=pathlib.Path('/home/rebecca/gemma4-behavior-sampling-east5-20261009')" in r and "'gemma4-behavior-sampling'" in r

def test_prompts_match_step153():
    _,m=manifest();w=Path('/home/rebecca/gemma4-sft80-rlvr-step153-eval-20261004/worker.py').read_text()
    assert "RL_SYSTEM='"+m['prompt']['rl_system_prompt']+"'" in w
    assert m['prompt']['math500_standard_suffix']=='\nPlease reason step by step, and put your final answer within \\boxed{}.'
    assert "\\nPlease reason step by step, and put your final answer within \\\\boxed{}." in w
