import json

import pytest

from observe_workloads import PROBE


def probe(tmp_path, capsys, kind='olmo', step=20):
    exec(PROBE, {'ROOT':str(tmp_path), 'KIND':kind, 'STEP':step})
    return json.loads(capsys.readouterr().out)


def manifest():
    return dict(complete=True,checkpoint_step=20,seed=0,
        model='dureduck/Olmo-3-7B-PostTraining8K-SFT-step-20',
        model_revision='3fe7c5882eb3b978b1b1fae021a1f8a0186e5654',
        protocol='olmo3-posttraining8k-step20-aime2225-tailsft-v1',
        aime_dataset_revision='73e1eba765ad5847cdb5d1e2e7aaf7b22b585798',
        request_count=3840,sample_count=120)


def write_manifest(tmp_path, value):
    path=tmp_path/'olmo/step-20/outputs-corrected/seed-0/finalize/protocol-manifest.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value))


def test_log_alone_is_not_completion(tmp_path,capsys):
    path=tmp_path/'olmo/step-20/logs/seed-0-corrected.log'
    path.parent.mkdir(parents=True)
    path.write_text('{"complete": true}')
    assert not probe(tmp_path,capsys)['complete']


def test_exact_canonical_manifest_is_completion(tmp_path,capsys):
    write_manifest(tmp_path,manifest())
    result=probe(tmp_path,capsys)
    assert result['complete'] and result['phase']=='completed'


@pytest.mark.parametrize('key,value',[
    ('checkpoint_step',40),('seed',1),('model_revision','wrong'),
    ('aime_dataset_revision','wrong'),('request_count',32),
    ('sample_count',1),('complete',1),('seed',False)])
def test_wrong_identity_or_counts_are_not_complete(tmp_path,capsys,key,value):
    data=manifest();data[key]=value
    write_manifest(tmp_path,data)
    assert not probe(tmp_path,capsys)['complete']


def test_non_object_manifest_is_not_complete(tmp_path,capsys):
    write_manifest(tmp_path,[])
    assert not probe(tmp_path,capsys)['complete']


def test_geo3k_counts_only_finished_optimizer_updates(tmp_path,capsys):
    path=tmp_path/'geo3k/full-batch-batched-validation.log'
    path.parent.mkdir(parents=True)
    path.write_text('optimizer_step=1 loss=0.0003\noptimizer_step=2 iteration=1/1\n')
    result=probe(tmp_path,capsys,'geo3k',0)
    assert result['optimizer_updates']==1
    assert not result['complete']


def test_olmo_reports_committed_chunks_without_declaring_complete(tmp_path,capsys):
    checkpoint=tmp_path/'olmo/step-20/checkpoints-corrected/seed-0/generation-test'
    checkpoint.mkdir(parents=True)
    cached={'request_count':3840,'chunks':[list(range(i,i+8)) for i in range(0,3840,8)],
        'checkpoint_identity':{'model_revision':manifest()['model_revision'],
          'generation_seed':0,'olmo3_fp32_rmsnorm_compatibility_patch':'easydel-0.3-olmo3-rmsnorm-fp32-20260818-v1'}}
    (checkpoint/'manifest.json').write_text(json.dumps(cached))
    (checkpoint/'predictions-000000.jsonl').write_text('committed')
    (checkpoint/'predictions-000001.jsonl.tmp').write_text('not committed')
    log=tmp_path/'olmo/step-20/logs/seed-0-corrected.log'
    log.parent.mkdir(parents=True)
    log.write_text(f'Saved 8 generated requests to {checkpoint}/predictions-000000.jsonl\n')
    result=probe(tmp_path,capsys)
    assert result['cached_predictions']==8
    assert not result['complete']


def test_out_of_scope_log_path_is_not_read(tmp_path,capsys):
    log=tmp_path/'olmo/step-20/logs/seed-0-corrected.log'
    log.parent.mkdir(parents=True)
    log.write_text('Saved 8 generated requests to /unrelated/generation-test/predictions-000000.jsonl\n')
    assert probe(tmp_path,capsys)['cached_predictions'] is None
