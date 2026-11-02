from pathlib import Path
import shlex
from hydra import initialize_config_dir,compose
from omegaconf import OmegaConf
R=Path('/home/rebecca/geo3k-parity-20260919')
s=(R/'run_verl.sh').read_text().split('python -m verl.trainer.main_ppo',1)[1].replace('\\\n',' ').replace('"$@"','').replace('${NGPUS_PER_NODE:-8}','8').replace('$ROOT',str(R))
args=shlex.split(s)
with initialize_config_dir(config_dir=str(R/'verl-reference/verl/trainer/config'),version_base=None):
 c=compose(config_name='ppo_trainer',overrides=args)
 assert c.data.train_batch_size==512 and c.trainer.total_training_steps==20
 assert c.actor_rollout_ref.actor.ppo_mini_batch_size==128
 (R/'verl-resolved.yaml').write_text(OmegaConf.to_yaml(c,resolve=False))
 print('VERL launcher schema validated against pinned source')
