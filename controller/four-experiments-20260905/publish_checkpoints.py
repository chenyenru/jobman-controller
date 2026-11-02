"""Run on Europe compute only: exact GCS manifest -> local disk -> public HF.

Read the existing HF credential from stdin; never store it or log it.
Only model tensors and inference metadata are published, not optimizer state.
"""
import concurrent.futures
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import urllib.request

from google.cloud import storage
from huggingface_hub import HfApi

BUCKET = 'rebecca_europe_west4'
PREFIX = ('afterpretraining/posttraining8k-sft/20260901-eval-curve-v2/'
          'olmo3-base7b-posttraining8k-one-epoch-evalcurve-20260901t0535z-r2/'
          'olmo3-7b-think-posttraining8k')
ROOT = Path('/home/rebecca/four-experiments-20260905/publication')
META = {'config.json', 'metadata.json', 'generation_config.json',
        'checkpoint_metadata.json', 'model_structure.json',
        'tensorstore_index.json', 'olmo3-sft-state.json'}


def zone():
    req = urllib.request.Request(
        'http://metadata.google.internal/computeMetadata/v1/instance/zone',
        headers={'Metadata-Flavor': 'Google'})
    with urllib.request.urlopen(req, timeout=10) as response:
        return response.read().decode().split('/')[-1]


def main():
    token = sys.stdin.read().strip()
    assert token, 'missing Hugging Face publishing credential'
    client = storage.Client(project='vision-mix')
    bucket = client.bucket(BUCKET)
    bucket.reload()
    assert zone().rsplit('-', 1)[0] == 'europe-west4'
    assert bucket.location.upper() == 'EUROPE-WEST4'
    api = HfApi(token=token)
    assert api.whoami()['name'] == 'dureduck'
    ROOT.mkdir(parents=True, exist_ok=True)
    assert not str(ROOT.resolve()).startswith('/home/rebecca/bucket/')
    filesystem = subprocess.check_output(
        ['findmnt', '-T', str(ROOT), '-n', '-o', 'FSTYPE'], text=True).strip()
    assert filesystem in {'ext4', 'xfs', 'btrfs'}, filesystem
    for step in (20, 40):
        repo = f'dureduck/Olmo-3-7B-PostTraining8K-SFT-step-{step}'
        report = ROOT / f'step-{step}-published.json'
        if report.exists():
            saved = json.loads(report.read_text())
            info = HfApi(token=False).model_info(repo, revision=saved['revision'])
            assert not info.private
            print(json.dumps(saved), flush=True)
            continue
        prefix = f'{PREFIX}/run-{step}'
        marker = json.loads(bucket.blob(prefix + '/_PUBLISHED.json').download_as_bytes())
        assert marker == {'status': 'complete', 'step': step}, marker
        manifest = json.loads(bucket.blob(prefix + '/PUBLISH-MANIFEST.json').download_as_bytes())
        assert manifest['step'] == step
        selected = []
        for entry in manifest['files']:
            path = PurePosixPath(entry['path'])
            assert not path.is_absolute() and '..' not in path.parts
            if path.parts[0] == 'model' or str(path) in META:
                selected.append(entry)
        assert any(e['path'].startswith('model/') for e in selected)
        assert META.issubset({e['path'] for e in selected})
        stage = ROOT / f'step-{step}'
        stage.mkdir(exist_ok=True)
        missing_bytes = sum(e['size'] for e in selected
                            if not (stage / e['path']).is_file()
                            or (stage / e['path']).stat().st_size != e['size'])
        assert shutil.disk_usage(ROOT).free > missing_bytes + 2 * 1024**3
        # Revalidate both endpoints before this bounded manifest-driven transfer.
        bucket.reload()
        assert zone().rsplit('-', 1)[0] == 'europe-west4'
        assert bucket.location.upper() == 'EUROPE-WEST4'

        def download(entry):
            path = stage / entry['path']
            if path.is_file() and path.stat().st_size == entry['size']:
                return
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + '.partial')
            blob = bucket.blob(prefix + '/' + entry['path'])
            blob.reload()
            assert int(blob.size) == entry['size']
            blob.download_to_filename(str(temporary), if_generation_match=blob.generation,
                                      checksum='crc32c')
            assert temporary.stat().st_size == entry['size']
            temporary.replace(path)

        print(f'DOWNLOADING step={step} files={len(selected)} bytes={sum(e["size"] for e in selected)}', flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for index, _ in enumerate(pool.map(download, selected), 1):
                if index % 250 == 0:
                    print(f'DOWNLOADED step={step} files={index}/{len(selected)}', flush=True)
        state = json.loads((stage / 'olmo3-sft-state.json').read_text())
        assert state['step'] == step and state['checkpoint_class'] == 'permanent'
        assert json.loads((stage / 'metadata.json').read_text())['step'] == step
        (stage / 'PUBLISH-MANIFEST.json').write_text(json.dumps({
            'step': step, 'source': 'gs://' + BUCKET + '/' + prefix,
            'source_region': 'europe-west4', 'optimizer_included': False,
            'files': selected}, indent=2) + '\n')
        (stage / '_PUBLISHED.json').write_text(json.dumps(marker) + '\n')
        (stage / 'README.md').write_text(
            f'---\nlibrary_name: easydel\npipeline_tag: text-generation\n---\n\n'
            f'# OLMo 3 PostTraining8.8K SFT — step {step}\n\n'
            'Native EasyDeL checkpoint from the same eval-curve run as step 80.\n'
            'Contains model state and inference metadata; optimizer state is omitted.\n'
            'Download from Hugging Face to TPU-local disk at an immutable revision.\n')
        assert not api.repo_exists(repo), 'target exists without a verified local publication report'
        api.create_repo(repo_id=repo, repo_type='model', private=False)
        api.update_repo_settings(repo_id=repo, repo_type='model', private=False)
        commit = api.upload_folder(repo_id=repo, folder_path=str(stage),
                                   commit_message=f'Publish verified step-{step} model checkpoint')
        info = HfApi(token=False).model_info(repo, revision=commit.oid, files_metadata=True)
        assert not info.private
        remote = {s.rfilename: s for s in info.siblings}
        for entry in selected:
            assert remote[entry['path']].size == entry['size']
        saved = {'step': step, 'repo': repo, 'revision': commit.oid, 'public': True,
                 'files': len(selected), 'model_bytes': sum(e['size'] for e in selected),
                 'source_region': 'europe-west4'}
        with report.open('x') as stream:
            json.dump(saved, stream)
        print('VERIFIED_PUBLIC ' + json.dumps(saved), flush=True)
        # Remove only this tool's re-downloadable staging after public verification.
        assert stage == ROOT / f'step-{step}' and not stage.is_symlink()
        shutil.rmtree(stage)


if __name__ == '__main__':
    main()
