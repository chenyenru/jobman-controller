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
ADDED={'sftrl73':'checkpoint-addendum-sftrl73','rl0_233':'checkpoint-addendum-rl0_233','sft233':'checkpoint-addendum-sft233','human233':'checkpoint-addendum-human233'}   # added after manifest v6, recorded in create-once addenda

def test_required_files():
    need=['controller.py','worker.py','behavior_sampling.py','remote_agent.py','east_stage.py','bootstrap_east.py','make_manifest.py','README.md',
          'manifest/current','manifest/subset.json','reference/gsm8k/protocol.json','reference/math500/protocol.json',
          *[f'sources/{c}.json' for c in CKPTS],'sources/human233.json','sources/human233-excluded-20261009.json',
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
    assert json.loads((P/'sources'/'human233-excluded-20261009.json').read_text())['status'].startswith('EXCLUDED')   # superseded 2026-10-16, kept
    # Checkpoints added after manifest v6 (user 2026-10-15) are recorded in create-once addenda that reference the v6 hash.
    v,_=manifest();mh=(P/'manifest'/f'protocol-{v}.sha256').read_text().split()[0]
    for c,name in ADDED.items():
        a=P/'manifest'/f'{name}.json';assert sha(a)==(P/'manifest'/f'{name}.sha256').read_text().split()[0]
        ad=json.loads(a.read_text());assert ad['applies_to_manifest_sha256']==mh
        s=json.loads((P/'sources'/f'{c}.json').read_text())
        assert s['region']=='us-east5' and s['bucket']=='rebecca_east5' and s['load_parameters_path'].startswith('gs://rebecca_east5/afterpretraining/')
        assert ad['checkpoints'][c]['load_parameters_path']==s['load_parameters_path'] and ad['checkpoints'][c]['source_sha256']==sha(P/'sources'/f'{c}.json')
        # RL actor checkpoints nest the model under 'base'; SFT checkpoints have no prefix. Source and addendum must agree.
        assert s['restore_overrides']==[] and s['checkpoint_tree_prefix']==ad['checkpoints'][c]['checkpoint_tree_prefix'] and s['metadata_object']['generation']>0
        assert s['checkpoint_tree_prefix']==('base' if 'rl' in c else None),c   # human233: linen like base, no prefix

def test_controller_scope():
    t=(P/'controller.py').read_text()
    assert "CKPTS=['sft80','rl153','base','sft160','sftrl73','rl0_233','sft233','human233']" in t and "'rl153':['gsm8k','math500','gsm8k_rl','math500_rl']" in t
    assert "'sft233':['gsm8k','math500']" in t and "'human233':['gsm8k','math500']" in t
    assert "'sftrl73':['gsm8k_rl','math500_rl','gsm8k','math500']" in t and "'rl0_233':['gsm8k_rl','math500_rl','gsm8k','math500']" in t
    s=json.loads((P/'sources'/'rl0_233.json').read_text())   # user-approved one-off cross-region copy: provenance must stay recorded
    assert s['copy']['source_bucket_location']=='US-CENTRAL1' and s['copy']['destination_bucket_location']=='US-EAST5' and 'crc32c identical' in s['copy']['verified']
    assert "'v5p-16':('us-east5-a',2,4)" in t and "'v6e-8':('us-east5-b',1,8)" in t
    # v6e-32 excluded: whole-slice batch 16 OOMs; the 2026-10-10 two-half split failed init and preceded maintenance events.
    assert "'v6e-32'" not in t.split('\nPLACEMENTS=')[1].split('\n')[0]
    for f in ('controller.py','worker.py','remote_agent.py','behavior_sampling.py'):
        s=(P/f).read_text();assert 'huggingface_hub' not in s and 'hf_hub' not in s and 'gemma4-sft80-rlvr-step153-eval-20261004/shards' not in s,f
    r=(P/'remote_agent.py').read_text();assert "P=pathlib.Path('/home/rebecca/gemma4-behavior-sampling-east5-20261009')" in r and "'gemma4-behavior-sampling'" in r

def test_prompts_match_step153():
    _,m=manifest();w=Path('/home/rebecca/gemma4-sft80-rlvr-step153-eval-20261004/worker.py').read_text()
    assert "RL_SYSTEM='"+m['prompt']['rl_system_prompt']+"'" in w
    assert m['prompt']['math500_standard_suffix']=='\nPlease reason step by step, and put your final answer within \\boxed{}.'
    assert "\\nPlease reason step by step, and put your final answer within \\\\boxed{}." in w

def test_v6e64_single_host_parts():
    """User 2026-10-15: the v6e-64 runs as 16 single-host parts (ep2 x tp2, decode batch 4), canary first."""
    import sys,re;sys.path.insert(0,str(P))
    import controller as C
    C.state={}
    L=C.layout('v6e-64')
    assert (L['parts'],L['hosts'],L['devices'],L['ep'],L['tp'],L['fsdp'],L['batch'],L['job_questions'])==(16,1,4,2,2,1,4,1),L
    assert C.layout('v6e-8')['batch']==8 and C.layout('v6e-8')['parts']==1   # existing placements unchanged
    assert 'v6e-64' in C.UNVALIDATED_SPLIT and C.MAX_PLACEMENTS.get('v6e-64',1)==1
    node=dict(networkEndpoints=[dict(ipAddress=f'10.0.0.{i}') for i in range(16)])
    for part in (0,7,15):
        (env,)=C.split_env(node,[part],4)
        assert env['TPU_PROCESS_BOUNDS']=='1,1,1' and env['TPU_CHIPS_PER_PROCESS_BOUNDS']=='2,2,1' and env['TPU_PROCESS_ADDRESSES']=='127.0.0.1:8476'
        # the remote agent's allowlist and value pattern accept exactly these settings
        allowed={'TPU_PROCESS_BOUNDS','TPU_CHIPS_PER_PROCESS_BOUNDS','TPU_PROCESS_PORT','TPU_VISIBLE_CHIPS','TPU_PROCESS_ADDRESSES','CLOUD_TPU_TASK_ID'}
        assert set(env)<=allowed and all(re.fullmatch(r'[0-9.,:]+',v) for v in env.values()),env
