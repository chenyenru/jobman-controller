"""Registration preflight: required files exist; protocol, plan, placements and work distribution resolve without touching TPUs."""
import gzip, json, sys
from pathlib import Path
P = Path(__file__).resolve().parent
sys.path.insert(0, str(P))
for f in ['controller.py', 'worker.py', 'tracked.py', 'prepare_data.py', 'data/ids.json.gz', 'data/manifest.json', 'authorization.json',
          '/home/rebecca/gemma4-eval-minishards-20260919/runtime-bundle.json', '/home/rebecca/gemma4-eval-minishards-20260919/restore_runtime.py',
          '/home/rebecca/gemma4-eval-minishards-20260919/east_stage.py', '/home/rebecca/gemma4-eval-minishards-20260919/bootstrap_east.py',
          '/home/rebecca/.netrc']:
  assert (P / f).exists(), f
import controller
from worker import plan
proto = controller.protocol()
shards = controller.all_shards(); assert len(shards) == 234
st = controller.load_state(); assert set(st['placements']) == set(controller.PLACEMENTS)
for k, pl in controller.PLACEMENTS.items():
  o = controller.overrides_for(pl); assert any(x.startswith('load_parameters_path=gs://' + controller.REGIONS[controller.region_of(pl['zone'])]['bucket'] + '/') for x in o), k
  assert pl['devices'] == 4 * pl['fsdp'] * 2 // (1 if pl['hosts'] == 1 else 1) or pl['devices'] == pl['fsdp'] * 4 * 2, k
# distribution sanity on a copy of state
import copy
s = copy.deepcopy(st)
s['placements']['east5-v6e8']['current'] = dict(shards=[], static=False)
a = controller.pick(s, 'east5-v6e8', shards, 2)
s['placements']['east5-v6e8']['current']['shards'] = a
b = controller.pick(s, 'west4-v6e16', shards, 10, from_end=True)
assert a and b and not set(a) & set(b) and all(x not in st['collected'] for x in a + b), (a, b)
print('PREFLIGHT_OK', proto['protocol_hash'][:16], 'controller', controller.CODE_SHA[:12], 'collected', len(st['collected']), 'east5 first', a, 'v6e16 tail', b[:2])
