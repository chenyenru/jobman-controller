"""Validate the same-topology full-state continuation authorized by the user."""
import hashlib,json
from pathlib import Path

def validate(root, restore_step, recipe_hash, data_hash):
 root=Path(root);recipe=json.loads((root/'recipe.json').read_text());receipt=json.loads((root/'europe-import-receipt.json').read_text())
 if hashlib.sha256((root/'recipe.json').read_bytes()).hexdigest()!=recipe_hash:raise ValueError('Recipe hash mismatch')
 if (recipe['device_count'],recipe['process_count'],recipe['ici_fsdp_parallelism'],recipe['ici_tensor_parallelism'],recipe['gradient_accumulation_steps'],recipe['global_batch_size'])!=(16,4,16,1,2,32):raise ValueError('Source topology or batch changed')
 if restore_step!=1 or receipt['checkpoint_step']!=1 or not receipt['all_sha256_and_crc32c_verified']:raise ValueError('Incomplete checkpoint')
 expected=dict(checkpoint_kind='full-model-and-optimizer',recipe_hash=recipe_hash,data_hash=data_hash,optimizer_steps=1,consumed_microbatches=2)
 if receipt['native_metadata']!=expected:raise ValueError('Full-state recipe/data progress mismatch')
 return receipt
