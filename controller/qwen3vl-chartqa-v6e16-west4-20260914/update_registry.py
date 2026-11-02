from pathlib import Path

path = Path('/home/rebecca/.local/state/jobman/control-board.yaml')
old = '''- id: qwen3vl-8b-chartqa-rlvr-20260912
  title: "Qwen3-VL 8B \\xB7 ChartQA RLVR \\xB7 one pass"
  task_kind: training
  portable_task: /home/rebecca/controller/qwen3vl-chartqa-v6e32-20260914/config.yaml
  compatible_accelerators:
  - v6e-32
  allowed_regions:
  - us-east5
  artifact_buckets:
    us-east5:
    - rebecca_east5
  assigned_resource_ids:
  - us-east5-v6e32-five-20260914:4
  priority: high
'''
new = '''- id: qwen3vl-8b-chartqa-rlvr-20260912
  title: "Qwen3-VL 8B \\xB7 ChartQA RLVR \\xB7 one pass"
  task_kind: training
  portable_task: /home/rebecca/controller/qwen3vl-chartqa-v6e16-west4-20260914/config.yaml
  compatible_accelerators:
  - v6e-16
  allowed_regions:
  - europe-west4
  artifact_buckets:
    europe-west4:
    - rebecca_europe_west4
  assigned_resource_ids:
  - europe-west4-v6e16-20260914:0
  priority: high
'''
data = path.read_text()
assert data.count(old) == 1, 'exact ChartQA registry block changed'
temp = path.with_suffix('.yaml.tmp-chartqa-v6e16')
temp.write_text(data.replace(old, new))
temp.chmod(0o600)
temp.replace(path)
