"""Validate and compare immutable Gemma held-out artifacts."""
import hashlib, json, math, statistics
from collections import Counter
from pathlib import Path

ROOT = Path('/home/rebecca/.local/state/jobman/external-artifacts')
RUNS = {
    'pt_base': 'gemma3-base-heldout-sampled-k1-20260907',
    'old_pt_sft50': 'gemma98k-heldout-sampled-k1-13b2989',
    'new_it_sft609': 'gemma3-it-sft609-heldout-sampled-k1-20260907',
}
SETTINGS = ('validation_parquet_sha256','validation_id_sha256','validation_logical_sha256',
            'decoding','do_sample','seed','temperature','top_p','top_k','repetition_penalty',
            'max_model_length','max_output_tokens','max_num_batched_tokens','max_num_seqs',
            'request_batch_size','mesh','stop_token_ids')

def load(run):
    path = ROOT/run/'completed-standalone'
    raw = (path/'generations.jsonl').read_bytes()
    manifest = json.loads((path/'generation-manifest.json').read_text())
    metrics = json.loads((path/'metrics.json').read_text())
    provenance = json.loads((path/'checkpoint-provenance.json').read_text())
    sha = hashlib.sha256(raw).hexdigest()
    assert sha == manifest['generations_sha256'] == metrics['generations_sha256']
    generations = {r['id']:r for r in map(json.loads, raw.splitlines()) if r}
    scored = {r['id']:r for r in json.loads((path/'scored.json').read_text())}
    assert len(generations) == len(scored) == metrics['total'] == 445
    assert generations.keys() == scored.keys()
    assert sum(bool(r['answer_correct']) for r in scored.values()) == metrics['correct']
    assert sum(bool(r['parse_success']) for r in scored.values()) == metrics['parsed']
    for key,row in scored.items():
        assert row['response'] == generations[key]['response']
        assert row['generated_token_count'] == generations[key]['generated_token_count']
    return manifest, metrics, provenance, generations, scored

def exact_mcnemar(b, c):
    n=b+c
    if not n:return 1.0
    m=min(b,c)
    return min(1.0, 2*sum(math.comb(n,k) for k in range(m+1))/(2**n))

def summary(item):
    _, metrics, provenance, generations, scored = item
    lengths=sorted(r['generated_token_count'] for r in scored.values())
    return {
        'metrics':metrics,
        'provenance':provenance,
        'tokens':{'total':sum(lengths),'mean':statistics.mean(lengths),
                  'median':statistics.median(lengths),
                  'p90':lengths[int(.9*(len(lengths)-1))],
                  'p95':lengths[int(.95*(len(lengths)-1))],
                  'max':max(lengths)},
        'think_tag_count':sum('<think>' in r['response'] for r in scored.values()),
        'boxed_count':sum('\\boxed' in r['response'] for r in scored.values()),
        'finish_reasons':dict(Counter(r.get('finish_reason') or 'unknown' for r in scored.values())),
    }

data={name:load(run) for name,run in RUNS.items()}
new=data['new_it_sft609']
assert new[2] == {
    'model':'dureduck/gemma-3-1b-it-PostTraining9.8K-SFT-SmallBatch',
    'revision':'603b80626940eeaebfcffb4c755a75367cb14548',
    'step':609,
    'legacy_generator_sha256':new[2]['legacy_generator_sha256'],
    'evaluator_sha256':new[2]['evaluator_sha256'],
    'k':1,'expected_rows':445,
}
for field in SETTINGS:
    assert data['pt_base'][0][field] == new[0][field], field
for name,item in data.items():
    assert item[4].keys() == new[4].keys()
    for key in new[4]:
        assert all(item[4][key][f] == new[4][key][f] for f in ('dataset','problem','gold_answer'))

out={'runs':{name:summary(item) for name,item in data.items()},'paired':{}}
for reference in ('pt_base','old_pt_sft50'):
    a=data[reference][4]; b=new[4]
    pairs=Counter((bool(a[k]['answer_correct']),bool(b[k]['answer_correct'])) for k in a)
    regressions=pairs[(True,False)]; improvements=pairs[(False,True)]
    out['paired'][reference+'_vs_new']={
        'both_wrong':pairs[(False,False)],'both_correct':pairs[(True,True)],
        'reference_only':regressions,'new_only':improvements,
        'mcnemar_exact_two_sided_p':exact_mcnemar(regressions,improvements),
        'same_prompt_token_count':sum(data[reference][3][k]['prompt_token_count']==new[3][k]['prompt_token_count'] for k in a),
    }
print(json.dumps(out,indent=2,sort_keys=True,ensure_ascii=False))
