"""Build a relay publication spec from a DeepScaleR observed-durable record."""
BUCKET_REGION = {'rebecca_east5': 'us-east5', 'rebecca_central1': 'us-central1', 'rebecca_europe_west4': 'europe-west4'}
REPO = 'dureduck/qwen3-4b-base-deepscaler-sync-grpo-20260917'


def spec_for(durable, dry_run=False):
    uri = durable['weights']; assert uri.startswith('gs://') and uri.endswith('/weights')
    bucket, prefix = uri[5:].split('/', 1)
    step_dir = prefix.rsplit('/', 1)[0]; assert step_dir.endswith('step-%05d' % durable['step'])
    return dict(repo=REPO, step=durable['step'], bucket=bucket, region=BUCKET_REGION[bucket], weights_prefix=prefix,
                committed_object=step_dir + '/COMMITTED.json', dry_run=dry_run,
                source=dict(committed_uri='gs://%s/%s/COMMITTED.json' % (bucket, step_dir), step=durable['step'],
                            protocol_hash=durable.get('protocol_hash')))
