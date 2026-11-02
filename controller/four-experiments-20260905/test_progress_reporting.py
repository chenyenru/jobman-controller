import hashlib
import json
from pathlib import Path

import pytest

import import_gemma_base_result as gemma
import launch_posttraining98k_sft as sft


def checkpoint_reader():
    source = sft.REMOTE_PROBE.split('def checkpoint_progress(',1)[1].split('def bounded_publication_stage',1)[0]
    namespace = dict(Path=Path,json=json)
    exec('def checkpoint_progress('+source, namespace)
    return namespace['checkpoint_progress']


def test_checkpoint_counter_rejects_wrong_run_and_corruption(tmp_path):
    work=tmp_path/'hf-publication';work.mkdir()
    value=dict(run_id='run',profile='olmo3-7b-base-posttraining98k',optimizer_step=10,
               process_count=8,process_index=4,contains_model_state=True,contains_optimizer_state=True,
               source_manifest_sha256='a'*64)
    value['manifest_sha256']=hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    path=work/'recovery-step-10-process-004.json';path.write_text(json.dumps(value))
    read=checkpoint_reader()
    assert read(tmp_path,'run',value['profile'],8)['completed']==10
    assert read(tmp_path,'different',value['profile'],8) is None
    value['optimizer_step']=20;path.write_text(json.dumps(value))
    assert read(tmp_path,'run',value['profile'],8) is None


def test_cluster_counter_requires_all_distinct_workers():
    workers=[dict(optimizer_progress=dict(completed=10 if i==0 else 20,process_index=i,
                                         source_manifest_sha256='a'*64)) for i in range(8)]
    assert sft.aggregate_optimizer_progress(workers,8)['completed']==10
    assert sft.aggregate_optimizer_progress(workers[:-1],8) is None
    workers[1]['optimizer_progress']['process_index']=0
    assert sft.aggregate_optimizer_progress(workers,8) is None


def gemma_files():
    generations=b'{}\n'*445
    sha=hashlib.sha256(generations).hexdigest()
    parquet='be5dfae05b69d056c857add6fa3a416e15e7bbe90f7a8a15699fb29466d9e8e1'
    objects={'checkpoint-provenance.json':dict(model='google/gemma-3-1b-pt',
        revision='fcf18a2a879aab110ca39f8bffbccd5d49d8eb29',step=0,k=1,expected_rows=445),
        'generation-manifest.json':dict(run_id='gemma-base-heldout-sampled-k1-20260907',
         completed_rows=445,status='complete',decoding='sample',seed=1234,generations_sha256=sha,
         validation_parquet_sha256=parquet),
        'metrics.json':dict(total=445,generations_sha256=sha,validation_parquet_sha256=parquet)}
    return {**{k:json.dumps(v).encode() for k,v in objects.items()},'generations.jsonl':generations,'scored.parquet':b'test'}


def test_completed_import_checks_count_hash_and_model():
    files=gemma_files()
    assert gemma.validate(files)['total']==445
    files['generations.jsonl']+=b'{}\n'
    with pytest.raises(ValueError):gemma.validate(files)
    files=gemma_files();files['checkpoint-provenance.json']=b'{}'
    with pytest.raises(ValueError):gemma.validate(files)
