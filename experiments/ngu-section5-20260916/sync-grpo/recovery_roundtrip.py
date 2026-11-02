from checkpoint_io import *
step=1
evict_loaded_previous(step)
restore(step)
save(R/'regional-restore-verified.json',dict(optimizer_step=step,region='europe-west4',at=time.time(),protocol_hash=config()['protocol_hash']))
