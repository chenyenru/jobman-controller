"""Build a dedicated correctness-only GRPO configuration, never run legacy shell."""
import hashlib
import argparse
import json
from pathlib import Path
import yaml
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / 'protocol/gemma4-base-rlzero-west4-v1'
JOB = 'gemma4-rlzero-west4-grpo-smoke-r3'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile', choices=['west4-smoke', 'central-smoke'], default='west4-smoke')
    parser.add_argument('--attempt', choices=['r1','r2'], default='r1')
    args = parser.parse_args()
    central = args.profile == 'central-smoke'
    job = 'gemma4-rlzero-central-grpo-smoke-'+args.attempt if central else JOB
    config_name = ('rlzero_gemma_central_smoke_r2.yml' if args.attempt=='r2' else 'rlzero_gemma_central_smoke.yml') if central else 'rlzero_gemma_west4_smoke.yml'
    if args.attempt == 'r2' and not central:
        parser.error('r2 is an exact central-only KV sizing repair')
    bucket = 'rebecca_central1' if central else 'rebecca_europe_west4'
    region_label = 'central' if central else 'west4'
    manifest = json.loads((PROTOCOL / 'split-manifest.json').read_text())
    raw = (PROTOCOL / 'train.jsonl').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == manifest['artifact_sha256']['train.jsonl']
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == 7217
    assert {r['source_row'] for r in rows} == set(manifest['train_indices'])
    assert not {r['source_row'] for r in rows} & set(manifest['holdout_indices'])
    assert max(r['prompt_tokens'] for r in rows) <= 512
    pq.write_table(pa.Table.from_pylist([{k:r[k] for k in ('source_row','question','answer')}
                                       for r in rows]), PROTOCOL / 'train.parquet')
    # Reuse the pinned Gemma hardware defaults without executing any legacy
    # shell, config override, dataset loader, reward stack, or launch path.
    source = (ROOT / 'run_nonpathways.sh').read_text()
    start = source.index('base_config: "rl.yml"\nmodel_name: "gemma4-26b"')
    common = yaml.safe_load(source[start:source.index('\nYAML', start)])
    overlay = yaml.safe_load((ROOT / 'rlzero_correctness_overrides.yml').read_text())
    overlay['rl'] = dict(common['rl'], **overlay['rl'])
    common.update(overlay)
    common.update(
        run_name=job, wandb_run_name=job, use_chat_template=False,
        load_parameters_path=f'gs://{bucket}/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-eager-{region_label}-v1/0/items',
        base_output_directory=f'gs://{bucket}/afterpretraining/grpo-gsm8k/rlzero/'+job,
        hf_train_files=str(PROTOCOL / 'train.parquet'),
        data_template_path=str(ROOT / 'rlzero_data_template.json'),
        train_fraction=1.0, num_epoch=1, num_batches=1,
        learning_rate_schedule_steps=225,
        train_micro_batch_size=2 if central else 1, rollout_micro_batch_size=16,
        eval_interval=0, ici_fsdp_parallelism=16 if central else 8, ici_tensor_parallelism=2,
        ici_expert_parallelism=1, rollout_data_parallelism=1,
        rollout_tensor_parallelism=2, rollout_expert_parallelism=16 if central else 8,
        enable_expert_parallel=True, async_scheduling=False,
        max_num_seqs=8, max_num_batched_tokens=4096,
        enable_tunix_perf_metrics=False, checkpoint_period=100,
        max_num_checkpoints_to_keep=1, stop_strings=None,
    )
    (ROOT / config_name).write_text(yaml.safe_dump(common,sort_keys=False))
    (ROOT / 'rlzero_data_template.json').write_text(json.dumps({'SYSTEM_PROMPT':'','TEMPLATE':'{question}'})+'\n')
    print(json.dumps({'config':str(ROOT/config_name),
        'train_rows':len(rows),'production_updates':225,'production_tail_dropped':17,
        'smoke_updates':1,'prompt_microbatch':2 if central else 1,'expanded_actor_reference_batch':16 if central else 8,
        'train_parquet_sha256':hashlib.sha256((PROTOCOL/'train.parquet').read_bytes()).hexdigest()},indent=2))


if __name__ == '__main__':
    main()
