"""Publish/restore one complete local checkpoint to same-region immutable GCS.

No bucket listings. One archive plus one create-once receipt per checkpoint.
The controller can retain receipt metadata; checkpoint payload stays regional.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
from pathlib import Path
import shutil
import subprocess
import tarfile
import urllib.request


def region():
    req=urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'})
    with urllib.request.urlopen(req,timeout=10) as response:
        zone=response.read().decode().strip().split('/')[-1]
        match=re.fullmatch(r'([a-z]+(?:-[a-z]+)+[0-9]+)-[a-z][a-z0-9]*',zone)
        if match is None:
            raise ValueError(f'Unknown compute region: invalid metadata zone {zone!r}')
        return match.group(1)


def local_disk(path):
    kind=subprocess.check_output(['findmnt','-T',str(path),'-n','-o','FSTYPE'],text=True).strip()
    if kind not in {'ext4','xfs','btrfs'}:
        raise ValueError(f'Checkpoint paths must be local disks, got {kind}')


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def checked_bucket(client,name):
    bucket=client.get_bucket(name)
    location=str(bucket.location or '').lower()
    here=region()
    region_pattern=r'[a-z]+(?:-[a-z]+)+[0-9]+'
    if not re.fullmatch(region_pattern,here) or not re.fullmatch(region_pattern,location):
        raise ValueError(f'Unknown or non-regional checkpoint location: compute={here!r}, bucket={location!r}')
    if str(getattr(bucket,'location_type',None)).lower()!='region':
        raise ValueError('Checkpoint bucket must have verified location_type=region')
    if location!=here:
        raise ValueError(f'Cross-region checkpoint transfer refused: compute={here}, bucket={location}')
    return bucket,here


def publish(args,client):
    bucket,here=checked_bucket(client,args.bucket)
    checkpoint=args.directory.resolve()/str(args.step)
    local_disk(checkpoint)
    # Called only after Orbax wait_until_finished, not by a directory poller.
    metadata=checkpoint/'_CHECKPOINT_METADATA'
    if not metadata.is_file(): raise ValueError('Checkpoint has no finalized Orbax metadata')
    state=json.loads(metadata.read_text())
    if not state.get('commit_timestamp_nsecs'):
        raise ValueError('Checkpoint is not committed')
    custom=state.get('custom_metadata',{})
    if custom.get('qwen3vl_full_state_schema_version')!=1:
        raise ValueError('Checkpoint is not a declared full model/optimizer state')
    if custom.get('total_updates')!=args.step:
        raise ValueError('Checkpoint optimizer step mismatch')
    object_name=f'{args.prefix}/checkpoint-{args.step:06d}.tar'
    receipt_blob=bucket.blob(object_name+'.json')
    if receipt_blob.exists():
        receipt=json.loads(receipt_blob.download_as_bytes())
        if (receipt['step']!=args.step or receipt['region']!=here
                or receipt.get('checkpoint_commit_timestamp_nsecs')!=state['commit_timestamp_nsecs']):
            raise ValueError('Existing checkpoint receipt identity mismatch')
        blob=bucket.get_blob(object_name)
        if blob is None or str(blob.generation)!=str(receipt['generation']):
            raise ValueError('Existing checkpoint payload generation mismatch')
        return receipt
    archive=args.directory.resolve()/f'publish-{args.step:06d}.tar'
    # Local traversal is allowed; no gcsfuse/network filesystem paths.
    with tarfile.open(archive,'w') as tar:
        for item in sorted(checkpoint.rglob('*')):
            if item.is_symlink(): raise ValueError('Checkpoint symlinks are not supported')
            tar.add(item,arcname=str(Path(str(args.step))/item.relative_to(checkpoint)),recursive=False)
    sha=digest(archive)
    blob=bucket.blob(object_name)
    old=bucket.get_blob(object_name)
    if old is not None:
        if (old.metadata or {}).get('sha256')!=sha or old.size!=archive.stat().st_size:
            raise ValueError('Immutable archive name is occupied by different bytes')
        blob=old
    else:
        blob.metadata={'sha256':sha,'step':str(args.step),'region':here}
        blob.upload_from_filename(str(archive),if_generation_match=0,timeout=600,checksum='crc32c')
    receipt={'schema':1,'bucket':args.bucket,'object':object_name,'generation':str(blob.generation),
             'bytes':archive.stat().st_size,'sha256':sha,'step':args.step,
             'rollout_step':custom.get('rollout_step'),'region':here,
             'checkpoint_commit_timestamp_nsecs':state['commit_timestamp_nsecs']}
    receipt_blob.upload_from_string(json.dumps(receipt,sort_keys=True),content_type='application/json',if_generation_match=0)
    # Delete only the generated temporary archive; local checkpoint + GCS persist.
    archive.unlink()
    return receipt


def restore(args,client):
    bucket,here=checked_bucket(client,args.bucket)
    args.directory.mkdir(parents=True,exist_ok=True)
    local_disk(args.directory)
    object_name=f'{args.prefix}/checkpoint-{args.step:06d}.tar'
    receipt=json.loads(bucket.blob(object_name+'.json').download_as_bytes())
    if receipt['bucket']!=args.bucket or receipt['region']!=here or receipt['step']!=args.step or receipt['object']!=object_name:
        raise ValueError('Restore receipt identity mismatch')
    if (args.directory/str(args.step)).exists():
        raise ValueError('Refusing to overwrite an existing local checkpoint')
    if shutil.disk_usage(args.directory).free < 2*receipt['bytes']+1024**3:
        raise ValueError('Insufficient local disk for archive plus restored checkpoint')
    archive=args.directory/f'restore-{args.step:06d}.tar'
    bucket.blob(object_name,generation=int(receipt['generation'])).download_to_filename(str(archive),checksum='crc32c')
    if digest(archive)!=receipt['sha256']: raise ValueError('Checkpoint archive SHA256 mismatch')
    with tarfile.open(archive,'r') as tar:
        members=tar.getmembers()
        for member in members:
            path=Path(member.name)
            if path.is_absolute() or '..' in path.parts or path.parts[0]!=str(args.step) or not (member.isfile() or member.isdir()):
                raise ValueError('Unsafe checkpoint archive member')
        tar.extractall(args.directory,members=members,filter='data')
    archive.unlink()
    return receipt


def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['publish','restore'])
    p.add_argument('--directory',required=True,type=Path)
    p.add_argument('--bucket',required=True)
    p.add_argument('--prefix',required=True)
    p.add_argument('--step',required=True,type=int)
    args=p.parse_args()
    if args.step<1 or args.prefix.startswith('/') or '..' in args.prefix.split('/'):
        raise ValueError('Invalid immutable checkpoint identity')
    from google.cloud import storage
    result=(publish if args.action=='publish' else restore)(args,storage.Client())
    print('DURABLE_CHECKPOINT='+json.dumps(result,sort_keys=True),flush=True)


if __name__=='__main__': main()
