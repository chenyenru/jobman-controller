from pathlib import Path
p=Path('/home/rebecca/geo3k-parity-20260919/source/qwen3vl/grpo/runner.py')
s=p.read_text();anchor='  rollout_step_iterator = itertools.count(restored_rollout_step + 1)'
assert s.count(anchor)==1
s=s.replace(anchor,"  from qwen3vl.grpo.parity_eval import evaluate as parity_evaluate\n  if total_updates == 0:\n    parity_evaluate(CONFIG, rollout, rollout_config, processor, wandb, rollout_step=0, optimizer_step=0)\n\n"+anchor)
anchor='    if reached_update_limit:\n      break'
assert s.count(anchor)==1
s=s.replace(anchor,'    parity_evaluate(CONFIG, rollout, rollout_config, processor, wandb, rollout_step=step, optimizer_step=total_updates)\n'+anchor)
p.write_text(s)
