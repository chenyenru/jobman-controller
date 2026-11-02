"""Controller-local assembly and metric validation for shared OLMo inference.

This helper never starts or stops a TPU/process. `prepare` emits a replay bundle
only after all 480 chunks are durably retained. A controller may SCP this bundle
to a proven-idle compatible TPU and use shared_inference_worker with finalize_dir.
`validate` is the only successful-experiment condition: generation alone is not.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tarfile

from shared_chunks import SharedChunks, canonical, digest, SCHEDULE
from shared_inference_worker import local, finalizer_provenance, atomic_json, REVISIONS


def artifact(directory, name):
    directory = local(directory)
    path = local(directory / name)
    if directory not in path.parents:
        raise RuntimeError('finalizer artifact escaped its local directory')
    return path


def prepare(ledger, experiment_id, destination, *, bundle=True):
    """Idempotent terminal assembly; no jobs or metric completion are inferred."""
    destination = local(destination)
    status = ledger.status(experiment_id)
    if status['completed'] != 3840 or status['done_chunks'] != 480:
        return dict(state='WAITING_GENERATION', completed=status['completed'], total=3840)
    ledger.finalize(experiment_id, destination)
    manifest = json.loads(artifact(destination, 'manifest.json').read_text())
    provenance = finalizer_provenance(destination, experiment_id, manifest)
    result = dict(state='AWAITING_METRIC_FINALIZATION', experiment_id=experiment_id,
                  assembly_dir=str(destination), completed=3840, total=3840,
                  experiment_complete=False, **provenance)
    if bundle:
        archive = local(destination.parent / (destination.name + '.tar.gz'))
        receipt = archive.with_name(archive.name + '.receipt.json')
        if archive.exists() and receipt.exists():
            saved = json.loads(receipt.read_text())
            if (saved.get('shared_provenance_sha256') != result['shared_provenance_sha256']
                    or saved.get('archive_sha256') != file_digest(archive)):
                raise RuntimeError('existing finalizer bundle checksum mismatch')
        elif archive.exists() or receipt.exists():
            raise RuntimeError('incomplete existing finalizer bundle; inspect before replacing')
        else:
            index = json.loads(artifact(destination, 'shared-provenance.json').read_text())
            names = ['manifest.json', 'COMPLETE.json', 'shared-provenance.json']
            names += [f'predictions-{number:06d}.jsonl' for number in range(480)]
            names += sorted({detail['producer_manifest_path'] for detail in index['chunks']})
            temporary = archive.with_name('.' + archive.name + '.' + str(os.getpid()) + '.tmp')
            with temporary.open('xb') as stream:
                os.chmod(temporary, 0o600)
                with tarfile.open(fileobj=stream, mode='w:gz') as output:
                    for name in names:
                        output.add(artifact(destination, name), arcname=name, recursive=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, archive)
            atomic_json(receipt, dict(archive_sha256=file_digest(archive),
                        shared_provenance_sha256=result['shared_provenance_sha256']))
        result.update(bundle=str(archive), bundle_sha256=file_digest(archive))
    return result


def file_digest(path):
    h = hashlib.sha256()
    with local(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def validate(assembly_dir, result_dir, experiment_id, step):
    """Require trusted complete assembly AND actual finalized metric artifacts."""
    manifest = json.loads(artifact(assembly_dir, 'manifest.json').read_text())
    provenance = finalizer_provenance(assembly_dir, experiment_id, manifest)
    protocol_path = artifact(result_dir, 'protocol-manifest.json')
    protocol = json.loads(protocol_path.read_text())
    expected = dict(complete=True, checkpoint_step=step, seed=0,
        model=f'dureduck/Olmo-3-7B-PostTraining8K-SFT-step-{step}', model_revision=REVISIONS[step],
        protocol=f'olmo3-posttraining8k-step{step}-aime2225-tailsft-v1', request_count=3840,
        sample_count=120, aime_dataset_revision='73e1eba765ad5847cdb5d1e2e7aaf7b22b585798',
        olmes_revision='5a51f502d463b8cdc4a2dcad7d7096c41ff1197e', **provenance)
    if any(type(protocol.get(k)) is not type(v) or protocol.get(k) != v for k, v in expected.items()):
        raise RuntimeError('final metric protocol/provenance differs from trusted completed assembly')
    metrics_path = artifact(result_dir, 'metrics.json')
    metrics_all_path = artifact(result_dir, 'metrics-all.jsonl')
    metrics = json.loads(metrics_path.read_text())
    metrics_all = [json.loads(line) for line in metrics_all_path.read_text().splitlines() if line.strip()]
    if not isinstance(metrics, dict) or not metrics or not metrics_all or any(not isinstance(r, dict) or not r for r in metrics_all):
        raise RuntimeError('final metric artifacts are empty or malformed')
    canonical(metrics)
    canonical(metrics_all)  # NaN/Infinity are not valid publishable metric values.
    return dict(state='SUCCEEDED', experiment_complete=True, experiment_id=experiment_id,
                completed=3840, total=3840, **provenance,
                artifacts_sha256={p.name: file_digest(p) for p in (protocol_path, metrics_path, metrics_all_path)})


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    assemble = commands.add_parser('prepare')
    assemble.add_argument('--ledger-root', required=True)
    assemble.add_argument('--experiment', required=True)
    assemble.add_argument('--destination', required=True)
    check = commands.add_parser('validate')
    check.add_argument('--assembly', required=True)
    check.add_argument('--results', required=True)
    check.add_argument('--experiment', required=True)
    check.add_argument('--step', type=int, choices=[20, 40], required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        result = prepare(SharedChunks(args.ledger_root), args.experiment, args.destination)
    else:
        result = validate(args.assembly, args.results, args.experiment, args.step)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
