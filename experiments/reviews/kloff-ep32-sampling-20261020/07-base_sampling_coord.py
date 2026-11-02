"""Question coordination between the two base-model GSM8K T=1 sampling experiments over the same 1,119 questions
(user 2026-10-20: "let them help with base T=1 sampling" -- the idle us-east5 v6e-32 / v6e-64 help the europe-west4 run).

Both experiments use the same subset (manifest/subset.json, identical bytes), the same task keys (base/gsm8k/<position>) and
the same per-question sampling keys (seed, 100000 + GSM8K index, position), so a question's 8 samples are the same protocol
whichever site produced them. Each controller skips positions the other site has completed or currently leases; the Europe
run works upward from position 0 and the us-east5 helper downward from the end, so they meet once. All state is local files
on this controller VM (no bucket reads)."""
import json
from pathlib import Path

SITES = {'gemma4-base-sampling-gsm8k-euw4-20261016': Path('/home/rebecca/gemma4-base-sampling-gsm8k-euw4-20261016'),
         'gemma4-base-sampling-gsm8k-east5-helper-20261020': Path('/home/rebecca/gemma4-base-sampling-gsm8k-east5-helper-20261020')}


def _completed(root):
    d = root / 'results' / 'base' / 'gsm8k'
    out = set()
    if d.is_dir():
        for f in d.glob('q*.ref.json'):
            out.add('base/gsm8k/' + f.name[1:-len('.ref.json')])
    return out


def _leased(root):
    try:
        s = json.loads((root / 'state.json').read_text())
    except Exception:
        return set()
    out = set()
    for w in s.get('workers', {}).values():
        a = w.get('assignment')
        if a and not w.get('retired'):
            out.update(a.get('keys', [a.get('key')]))
    return out


def taken_elsewhere(me):
    """Task keys the other site has completed or currently leases."""
    out = set()
    for e, root in SITES.items():
        if e != me:
            out |= _completed(root) | _leased(root)
    return out


def completed_anywhere():
    out = set()
    for root in SITES.values():
        out |= _completed(root)
    return out


def all_covered(questions):
    keys = {f'base/gsm8k/{i:03d}' for i in range(questions)}
    return keys <= completed_anywhere()
