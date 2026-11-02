"""Cross-region resume policy shared by the DeepScaleR dispatcher and recovery.

User policy (2026-09-21): when the target TPU's region already holds a checkpoint
of this lineage within MAX_GAP optimizer steps of the latest, resume from it.
Beyond that gap, publish the latest through the source-region HF publisher.
"""
import json
from pathlib import Path

MAX_GAP = 10
BUCKET_REGION = {'rebecca_east5': 'us-east5', 'rebecca_europe_west4': 'europe-west4', 'rebecca_central1': 'us-central1'}
REGION_BUCKET = {region: bucket for bucket, region in BUCKET_REGION.items()}


def candidate_uris(root, bucket_name):
    """COMMITTED.json URIs in bucket_name that this run has recorded."""
    root = Path(root)
    uris = set()
    for path in [root / 'imported.json', root / 'observed-durable.json', *sorted((root / 'history').glob('*/imported.json'))]:
        try:
            record = json.loads(path.read_text())
        except Exception:
            continue
        for key in ('training', 'source_committed_uri'):
            value = record.get(key) or ''
            if value.startswith('gs://' + bucket_name + '/'):
                uris.add(value if value.endswith('/COMMITTED.json') else value.rsplit('/', 1)[0] + '/COMMITTED.json')
    return sorted(uris)


def region_local_checkpoint(root, latest, bucket_name, max_gap=MAX_GAP):
    """Newest commit of latest's lineage already in bucket_name, within max_gap steps.

    Exact reads of commits the run recorded, executed inside bucket_name's own
    region (no cross-region reads); never lists the bucket.
    """
    import sys
    sys.path.insert(0, '/home/rebecca/controller/central-recovery-20260920')
    from regional_reads import query
    names = [uri.split('gs://' + bucket_name + '/', 1)[1] for uri in candidate_uris(root, bucket_name)]
    if not names:
        return None
    texts = query(bucket_name, read=names)['text']
    lineage = (latest.get('protocol_hash'), latest.get('dataset_revision'), latest.get('seed'))
    best = None
    for name in names:
        if texts.get(name) is None:
            continue
        commit = json.loads(texts[name])
        if (commit.get('protocol_hash'), commit.get('dataset_revision'), commit.get('seed')) != lineage:
            continue
        if not latest['step'] - max_gap <= commit['step'] <= latest['step']:
            continue
        if not (commit.get('update') or {}).get('parameter_delta_norm', 0) > 0:
            continue
        if best is None or commit['step'] > best['step']:
            best = commit
    return best
