"""One evaluation job for the NGU-paper protocol (arXiv 2609.13443, Qwen3-4B-Base, App. D.2).

A job fixes a checkpoint, datasets and sampling. Engine, chat template, prompt
limit, response length and verifier are identical to the base AIME evaluation.
Results are saved per problem, so an interrupted job resumes where it stopped.
Usage: evaluate_paper.py <job.json> [prepare]
"""
import hashlib, importlib.metadata as md, json, os, pathlib, subprocess, sys, time

R = pathlib.Path(__file__).parent
T = pathlib.Path('/home/rebecca/gemma4-26b-gsm8k-runtime-v6e8-east5')
JOB = json.loads(pathlib.Path(sys.argv[1]).read_text())
OUT = R / 'results' / JOB['label']


def sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def canon(x): return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def save(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix('.tmp'); t.write_text(json.dumps(x, indent=2) + '\n'); t.replace(p)


def progress(phase, **kw): save(OUT / 'progress.json', {'phase': phase, 'at': time.time(), 'label': JOB['label'], **kw})


def prepare():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(R / 'model', local_files_only=True)
    tok.chat_template = (R / 'chat-template.jinja').read_text()
    assert tok.eos_token_id == 151643
    datasets = {}
    for d in JOB['datasets']:
        rows = pq.read_table(R / 'data' / (d['name'] + '.parquet')).to_pylist()
        assert len(rows) == d['count'] and sha(R / 'data' / (d['name'] + '.parquet')) == d['sha256'], d['name']
        prompts = [tok.apply_chat_template([{'role': 'user', 'content': next(m['content'] for m in r['messages'] if m['role'] == 'user').strip()}],
                                           add_generation_prompt=True, tokenize=False) for r in rows]
        ids = tok(prompts, add_special_tokens=False)['input_ids']
        assert max(map(len, ids)) <= 2048, ('Prompt length exceeds paper limit', d['name'], max(map(len, ids)))
        datasets[d['name']] = dict(rows=rows, prompts=prompts, ids=ids, meta=dict(d, prompt_list_sha256=canon(prompts), observed_max_prompt_tokens=max(map(len, ids))))
    s = JOB['sampling']
    args = {'model': str(R / 'model'), 'hf_overrides': {'architectures': ['MaxTextForCausalLM']},
            'additional_config': {'maxtext_config': {'model_name': 'qwen3-4b', 'scan_layers': False, 'load_parameters_path': str(R / JOB['checkpoint']['path']),
                                                     'weight_dtype': 'bfloat16', 'dtype': 'bfloat16', 'allow_split_physical_axes': True}},
            'tensor_parallel_size': 8, 'max_model_len': 10240, 'max_num_seqs': 32, 'max_num_batched_tokens': 4096, 'gpu_memory_utilization': 0.9,
            'seed': 1, 'dtype': 'bfloat16', 'kv_cache_dtype': 'auto', 'generation_config': 'vllm', 'enable_prefix_caching': True}
    sampling = {'n': s['n'], 'temperature': s['temperature'], 'top_p': s['top_p'], 'top_k': -1, 'min_p': 0.0, 'max_tokens': 8192, 'seed': None,
                'stop': None, 'stop_token_ids': [], 'ignore_eos': False, 'repetition_penalty': 1.0, 'presence_penalty': 0.0, 'frequency_penalty': 0.0}
    p = {'schema_version': 1, 'protocol': JOB['protocol'], 'label': JOB['label'], 'purpose': JOB['purpose'], 'training_step': JOB['step'],
         'checkpoint': JOB['checkpoint'], 'model': 'Qwen/Qwen3-4B-Base', 'model_revision': json.loads((R / 'models-metadata.json').read_text())['sha'],
         'datasets': {k: v['meta'] for k, v in datasets.items()}, 'samples_per_problem': s['n'], 'num_fewshot': 0, 'seed': 1,
         'seed_note': 'Engine seed 1; per-request seed unsupported by TPU JAX backend', 'chat_template_name': 'qwen_instruct_user_boxed_math',
         'chat_template': tok.chat_template, 'system_prompt': None, 'max_prompt_tokens': 2048, 'max_new_tokens': 8192, 'max_model_len': 10240,
         'eos_token_id': tok.eos_token_id, 'sampling': sampling, 'engine': args,
         'runtime_versions': {n: md.version(n) for n in ['jax', 'jaxlib', 'libtpu', 'flax', 'orbax-checkpoint', 'transformers', 'torch', 'numpy', 'vllm', 'tpu-inference', 'maxtext']},
         'sources': {n: sha(R / n) for n in ['evaluate_paper.py', 'score.py', 'open_instruct/math_utils.py', 'chat-template.jinja', 'score_batch.py']},
         'backend_source_hashes': {str(q.relative_to(T / 'maxtext')): sha(q) for q in [T / 'maxtext/src/maxtext/integration/vllm/maxtext_vllm_adapter/adapter.py',
                                                                                         T / 'maxtext/src/maxtext/inference/maxengine/maxengine.py', T / 'maxtext/src/maxtext/models/qwen3.py']},
         'verifier': 'Reference MathVerifier flexible extraction (same scorer-venv as base AIME eval)',
         'metric': 'pass@1 = mean correct over samples; difficulty buckets from base pass@64 at T=0.7/top-p 0.8'}
    p['protocol_hash'] = canon(p)
    path = OUT / 'protocol.json'
    if path.exists(): assert json.loads(path.read_text()) == p, 'Protocol changed'
    else: save(path, p)
    return p, datasets, tok


def main():
    p, datasets, tok = prepare()
    if len(sys.argv) > 2 and sys.argv[2] == 'prepare': print(json.dumps(p)); return

    def score(texts, label):
        out = subprocess.run([str(R / 'scorer-venv/bin/python'), str(R / 'score_batch.py')], input=json.dumps([{'text': t, 'label': label} for t in texts]),
                             capture_output=True, text=True, check=True, timeout=600)
        return json.loads(out.stdout)
    assert score(['The answer is \\boxed{42}'], '42')[0]['correct'] and not score(['The answer is \\boxed{41}'], '42')[0]['correct']
    import maxtext.integration.vllm.maxtext_vllm_adapter as adapter
    from vllm import LLM, SamplingParams
    adapter.register(); progress('ENGINE_INIT', protocol_hash=p['protocol_hash'])
    engine = LLM(**p['engine']); sampling = SamplingParams(**p['sampling'])
    n = p['samples_per_problem']
    for name, d in datasets.items():
        for i, row in enumerate(d['rows']):
            outpath = OUT / name / f'problem-{i:05d}.json'
            if outpath.exists():
                assert json.loads(outpath.read_text())['protocol_hash'] == p['protocol_hash']; continue
            progress('GENERATING', dataset=name, problem_index=i, protocol_hash=p['protocol_hash'])
            o = engine.generate([{'prompt_token_ids': d['ids'][i]}], sampling, use_tqdm=False)[0]
            assert list(o.prompt_token_ids) == d['ids'][i] and len(o.outputs) == n
            texts = [tok.decode(list(q.token_ids), skip_special_tokens=True) for q in o.outputs]
            scores = score(texts, row['ground_truth'])
            completions = []
            for q, text, sc in zip(o.outputs, texts, scores, strict=True):
                tokens = list(q.token_ids); assert 0 < len(tokens) <= 8192 and q.finish_reason in ('stop', 'length')
                completions.append({'index': q.index, 'text': text, 'token_ids': tokens, 'generated_tokens': len(tokens),
                                    'finish_reason': q.finish_reason, 'stop_reason': q.stop_reason, **sc})
            save(outpath, {'dataset': name, 'problem_index': i, 'ground_truth': row['ground_truth'], 'protocol_hash': p['protocol_hash'], 'completions': completions})
    progress('COMPLETE', protocol_hash=p['protocol_hash']); os._exit(0)


if __name__ == '__main__':
    main()
