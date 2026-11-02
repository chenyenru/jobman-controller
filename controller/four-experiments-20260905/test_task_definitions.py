from pathlib import Path

from jobman.config import load_task


def test_active_task_definitions_resolve_to_snapshot_scripts():
    root=Path(__file__).parent/'tasks'
    expected={
      'olmo-step20-v6e8.yaml':['20','3fe7c5882eb3b978b1b1fae021a1f8a0186e5654'],
      'olmo-step40-v6e8.yaml':['40','1dae65b0c77415649320b8e1cef1f1adc8173cac'],
      'qwen3vl-geo3k-v6e8.yaml':[],
    }
    for name,args in expected.items():
        task=load_task(root/name,num_workers=1)
        assert task.config.source.mode=='preinstalled'
        assert task.config.run.workers==[0]
        assert task.config.run.args==args
        assert task.script.is_file()


def test_geo3k_production_is_gated_and_preserves_full_target():
    script=(Path(__file__).parent/'tasks/run_geo3k_production.sh').read_text()
    assert script.index('production-authorization.json')<script.index('exec python')
    assert 'durable_restore_validated' in script and 'checkpoint_upload_approved' in script
    assert 'training.max_steps=248' in script and 'checkpoint.resume_step=4' in script
