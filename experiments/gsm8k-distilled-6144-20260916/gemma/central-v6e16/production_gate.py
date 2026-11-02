"""Fail-closed production entry gate; never manufactures validation receipts."""
import hashlib
import json
from pathlib import Path


def validate(root, restore_step, recipe_hash, data_hash):
    root = Path(root)
    if restore_step != 2:
        raise ValueError('Production must resume durable step2; step-zero is forbidden')
    recovery = json.loads((root / 'step2-recovery-receipt.json').read_text())
    if (recovery['optimizer_step'], recovery['recipe_hash'], recovery['data_hash']) != (2, recipe_hash, data_hash):
        raise ValueError('Production checkpoint/data/recipe binding differs')
    # Must be supplied only after the exact-topology generated text is reviewed.
    review = json.loads((root / 'production-validation.json').read_text())
    expected = dict(recipe_hash=recipe_hash, data_hash=data_hash, restore_step=2,
                    device_count=16, process_count=4, full_state_restore_passed=True,
                    optimizer_update_passed=True, generated_text_review_passed=True)
    if any(review.get(k) != v for k, v in expected.items()):
        raise ValueError('Production validation is incomplete or belongs to another configuration')
    for key in ('recovery_evidence', 'generated_text_evidence'):
        item = review[key]
        path = root / item['name']
        if path.parent != root or not path.is_file():
            raise ValueError('Validation evidence must be an exact local artifact')
        if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('Validation evidence changed: ' + key)
    return review
