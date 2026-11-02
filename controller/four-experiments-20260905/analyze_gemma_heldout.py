"""Reproduce paired held-out summary from immutable completed artifacts (stdlib)."""
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path('/home/rebecca/.local/state/jobman/external-artifacts')
RUNS = {'base': 'gemma3-base-heldout-sampled-k1-20260907', 'sft': 'gemma98k-heldout-sampled-k1-13b2989'}
SETTINGS = ('validation_parquet_sha256', 'validation_id_sha256', 'validation_logical_sha256', 'decoding', 'do_sample', 'seed', 'temperature', 'top_p', 'top_k', 'repetition_penalty', 'max_model_length', 'max_output_tokens', 'max_num_batched_tokens', 'max_num_seqs', 'request_batch_size', 'mesh', 'stop_token_ids')

def load(name):
    path = ROOT/RUNS[name]/'completed-standalone'
    raw = (path/'generations.jsonl').read_bytes()
    manifest = json.loads((path/'generation-manifest.json').read_text())
    metrics = json.loads((path/'metrics.json').read_text())
    assert hashlib.sha256(raw).hexdigest() == manifest['generations_sha256'] == metrics['generations_sha256']
    # Split bytes on newlines: response strings can contain Unicode line separators.
    generations = {r['id']: r for r in map(json.loads, raw.splitlines()) if r}
    scored = {r['id']: r for r in json.loads((path/'scored.json').read_text())}
    assert len(generations) == len(scored) == metrics['total'] == 445
    assert generations.keys() == scored.keys()
    for key, row in scored.items():
        assert row['response'] == generations[key]['response']
        assert row['generated_token_count'] == generations[key]['generated_token_count']
    assert sum(r['answer_correct'] for r in scored.values()) == metrics['correct']
    assert sum(r['parse_success'] for r in scored.values()) == metrics['parsed']
    return manifest, metrics, generations, scored

def main():
    data = {name: load(name) for name in RUNS}
    for field in SETTINGS:
        assert data['base'][0][field] == data['sft'][0][field], field
    base, sft = data['base'][3], data['sft'][3]
    assert base.keys() == sft.keys()
    for key in base:
        assert all(base[key][f] == sft[key][f] for f in ('dataset', 'problem', 'gold_answer'))
        assert data['base'][2][key]['prompt_token_count'] == data['sft'][2][key]['prompt_token_count']
    out = {'shared_settings': {k:data['base'][0][k] for k in SETTINGS}, 'runs': {}}
    for name, (_, metrics, generations, scored) in data.items():
        lengths = sorted(r['generated_token_count'] for r in scored.values())
        correct = [{k:r[k] for k in ('id', 'gold_answer', 'extracted_answer', 'normalized_answer', 'parse_method')} for r in scored.values() if r['answer_correct']]
        out['runs'][name] = dict(metrics=metrics, tokens=dict(total=sum(lengths), mean=statistics.mean(lengths), median=statistics.median(lengths), p90=lengths[int(.9*(len(lengths)-1))], p95=lengths[int(.95*(len(lengths)-1))], minimum=min(lengths), maximum=max(lengths)), think_tag_count=sum('<think>' in r['response'] for r in scored.values()), boxed_count=sum('\\boxed' in r['response'] for r in scored.values()), parse_methods=dict(Counter(r['parse_method'] or 'unparsed' for r in scored.values())), correct=correct)
    out['paired_correctness'] = dict(Counter(f"base={int(base[k]['answer_correct'])},sft={int(sft[k]['answer_correct'])}" for k in base))
    out['paired_parsing'] = dict(Counter(f"base={int(base[k]['parse_success'])},sft={int(sft[k]['parse_success'])}" for k in base))
    out['sft_longer_examples'] = sum(sft[k]['generated_token_count'] > base[k]['generated_token_count'] for k in base)
    out['paired_median_token_delta'] = statistics.median(sft[k]['generated_token_count']-base[k]['generated_token_count'] for k in base)
    print(json.dumps(out, indent=2, ensure_ascii=False))

if __name__ == '__main__':
    main()
