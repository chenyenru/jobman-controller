"""Publish exact same-region full-state archives; no listing or deletion."""
from pathlib import Path
import hashlib,json
from huggingface_hub import HfApi,CommitOperationAdd
from google.cloud import storage
from checkpoint_archive import checked_bucket
R=Path('/home/rebecca/geo3k-parity-20260919');P=json.loads((R/'protocol.json').read_text())

def publish(step):
    if not json.loads((R/'current-task.json').read_text())['recovery']['hf_publication_enabled']:
        return dict(disabled=True,step=step,reason='User opted out of Hugging Face publication')
    marker=R/f'hf-upload-{step:06d}.json'
    if marker.exists():return json.loads(marker.read_text())
    bucket,region=checked_bucket(storage.Client(),'rebecca_east5')
    object_name=P['experiment_id']+f'/checkpoint-{step:06d}.tar'
    rec=json.loads(bucket.blob(object_name+'.json').download_as_bytes())
    assert rec['region']==region and rec['step']==step and rec['object']==object_name and rec['bucket']=='rebecca_east5'
    blob=bucket.blob(object_name,generation=int(rec['generation']));blob.reload()
    assert blob.size==rec['bytes'] and blob.metadata['sha256']==rec['sha256']
    api=HfApi();repo=P['recovery']['hf_repository'];assert api.whoami()['name']==repo.split('/')[0]
    info=api.repo_info(repo);assert not info.private
    path=f'checkpoints/update-{step:06d}/full-state.tar'
    existing=api.get_paths_info(repo,[path],revision=info.sha)
    if existing:
        assert existing[0].size==rec['bytes'] and existing[0].lfs.sha256==rec['sha256']
        revision=info.sha
    else:
        with blob.open('rb',chunk_size=64*1024**2) as stream:
            op=CommitOperationAdd(path,stream)
            assert op.upload_info.sha256.hex()==rec['sha256'] and op.upload_info.size==rec['bytes']
            metadata=dict(rec,manifest_sha256=hashlib.sha256((R/'protocol.json').read_bytes()).hexdigest(),restore_verified=False,data_state={'next_rollout_batch':rec['rollout_step'],'train_order_sha256':P['train_order_sha256']})
            commit=api.create_commit(repo,operations=[op,CommitOperationAdd(path+'.json',json.dumps(metadata).encode()),CommitOperationAdd('protocol.json',(R/'protocol.json').read_bytes()),CommitOperationAdd('train-order.json',(R/'train-order.json').read_bytes())],commit_message=f'Full resumable Geo3K state at optimizer update {step}',parent_commit=info.sha)
            revision=commit.oid
    remote=api.get_paths_info(repo,[path],revision=revision)[0]
    assert remote.size==rec['bytes'] and remote.lfs.sha256==rec['sha256']
    result=dict(repo=repo,revision=revision,path=path,step=step,sha256=rec['sha256'],uploaded=True,restore_verified=False)
    tmp=marker.with_suffix('.tmp');tmp.write_text(json.dumps(result));tmp.replace(marker)
    return result
if __name__=='__main__':
    import sys
    print(json.dumps(publish(int(sys.argv[1]))))
