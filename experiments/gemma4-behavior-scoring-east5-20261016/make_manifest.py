"""Write the versioned, create-once protocol manifest for gemma4-behavior-scoring-east5-20261016 (run before any scoring)."""
import hashlib, json, sys, time
from pathlib import Path
P = Path(__file__).parent
SAMPLING = Path('/home/rebecca/gemma4-behavior-sampling-east5-20261009')
VERSION = sys.argv[1] if len(sys.argv) > 1 else 'v1'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canonical(v): return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

SCORERS = ['base', 'sft80', 'sft160', 'sft233', 'rl153', 'sftrl73', 'rl0_233']
SETS = sorted(p.stem for p in (P / 'rollouts').glob('*.json'))
assert len(SETS) == 20, SETS
sm = json.loads((SAMPLING / 'manifest' / 'protocol-v6.json').read_text()); smh = canonical(sm)
assert smh == '2652159335edb57dec2ce0459e4d8d830dd2c72c166d81da88f05f068803d43e'

# Rollout index: every input shard by exact object + generation + sha256 (from the sampling run's completed result-refs).
index = {}
for s in SETS:
    refs = [r for r in json.loads((P / 'rollouts' / f'{s}.json').read_text()) if r.get('uri') and r.get('indexes')]
    assert sum(len(r['indexes']) for r in refs) == 200 and all(r['bucket'] == 'rebecca_east5' and r['bucket_region'] == 'us-east5' and r['manifest_hash'] == smh for r in refs), s
    index[s] = [dict(object=r['object'], generation=int(r['generation']), sha256=r['sha256'], indexes=r['indexes'], start=r['start'], size=r['size']) for r in refs]
ix = P / 'manifest' / 'rollouts-index.json'
if not ix.exists():
    ix.write_text(json.dumps(index, indent=1, sort_keys=True) + '\n')
assert json.loads(ix.read_text()) == index

scorers = {}
for i, c in enumerate(SCORERS):
    s = json.loads((P / 'sources' / f'{c}.json').read_text())
    assert s['region'] == 'us-east5' and s['bucket'] == 'rebecca_east5'
    scorers[c] = dict(order=i, label=s['label'], load_parameters_path=s['load_parameters_path'], checkpoint_tree_prefix=s.get('checkpoint_tree_prefix'),
                      restore_overrides=s.get('restore_overrides', []), metadata_object=s['metadata_object'], source_sha256=sha(P / 'sources' / f'{c}.json'))

code = {k: sm['code'][k] for k in ('attention_sha256', 'attention_op_sha256', 'engine_sha256', 'maxengine_sha256', 'inference_utils_sha256')}
code.update(score_worker_sha256=sha(P / 'score_worker.py'), maxtext_revision='cc79eb8b0172849875f9dd767946113dc9c40d28')

m = dict(
    version=VERSION, experiment='gemma4-behavior-scoring-east5-20261016',
    request=dict(date='2026-10-16', text='queue tier 2 on the tpus since behavioral sampling is now done (tier 2 = metrics that need only the likelihood of existing rollouts under checkpoints: KL to base on own samples, cross-likelihood matrix; held-out NLL / memorization gap / off-target NLL pending reference-set decisions)'),
    rollouts=dict(source_experiment='gemma4-behavior-sampling-east5-20261009', sampling_manifest_sha256=smh, sets=SETS, samples_per_question=8, questions_per_set=200,
                  subset_sha256=sha(P / 'manifest' / 'subset.json'), rollouts_index_sha256=sha(ix),
                  note='T=1 full-distribution samples; RL checkpoints sampled under std and RL prompts; each set scored with exactly the prompt it was sampled with'),
    scorers=scorers,
    sequence=dict(construction="prompt = the sample shard's stored prompt string tokenized with add_special_tokens=False (asserted equal to the stored prompt_tokens); completion = the stored completion token ids, plus the stop token when the sample stopped (rows[].terminal)",
                  scored_positions='every completion token incl. the stop token: log P_scorer(token_t | all earlier tokens)', max_tokens=8192),
    engine=dict(path='upstream MaxEngine.prefill(params, padded_tokens, true_length, return_prompt_logp=True) -> inference_utils.prompt_logprobs_from_prefill; no model or engine changes',
                padding_buckets=[1024, 1536, 2048, 3072, 4096, 6144, 8192], pipelining='v3: up to 4 prefills queued on the device before the oldest result is fetched; results read in order (same outputs as one-at-a-time)', precision='bfloat16 weights/compute (as sampled); per-token log-probs fp32 on output',
                overrides='as the sampling worker, except max_prefill_predict_length=8192, max_target_length=8224 (v2: per_device_batch_size x length must divide by num_vocab_tiling=16; v1 failed config validation at 8200), per_device_batch_size per layout',
                layouts={'v5p single-host part (v3 default)': '4 dev (one host, TPU_PROCESS_BOUNDS=1,1,1), ep2 tp2 fsdp1, pdbs 0.5; v5p-16 = 2 parts, v5p-32 = 4, v5p-64 = 8; one canary part per topology first',
                         'v5p whole slice (fallback if a single-host canary fails)': 'v5p-16 8 dev ep4 tp2 fsdp1; v5p-32 16 dev fsdp2; v5p-64 32 dev fsdp4; pdbs 0.5'},
                lease='64 questions per lease (v3)',
                excluded_topologies='v6e: an 8,192-token prefill materializes [8192 x 262144] fp32 logits plus log-softmax (~17 GB) on 32 GB chips already holding weights'),
    self_check=dict(when='first launch of each scorer', what="score the scorer's own samples for one question (8 sequences) and compare with the log-probs saved while sampling",
                    criteria='mean |scored - saved| <= 0.05 nats/token and Pearson corr >= 0.99; failure blocks launches'),
    priority=['phase 0: base scores all 20 sets (KL to base on own samples)', "phase 1: each scorer scores its own sets (diagonal; numerics check)", 'phase 2: every remaining scorer x set pair (cross-likelihood matrix)'],
    outputs=dict(object='gs://rebecca_east5/afterpretraining/evaluations/gemma4-behavior-scoring-east5-20261016/<manifest16>/scores/<scorer>/<set>/q<start>/<lease>-<sha256>.npz',
                 arrays='logp (scorer), saved (generator, from sampling), offsets; one row per sample with sums', region='us-east5 only; create-once uploads'),
    code=code,
    not_in_this_version=['held-out reasoning NLL (reference solutions: choice pending)', 'memorization gap (needs held-out teacher traces: availability pending)', 'off-target NLL (general-text corpus: choice pending)'],
)
out = P / 'manifest' / f'protocol-{VERSION}.json'
if out.exists():
    sys.exit(f'{out} exists (create-once)')
raw = json.dumps(m, indent=1, sort_keys=True)
out.write_text(raw + '\n'); h = canonical(m)
(P / 'manifest' / f'protocol-{VERSION}.sha256').write_text(h + '\n'); (P / 'manifest' / 'current').write_text(VERSION + '\n')
print(VERSION, h)
