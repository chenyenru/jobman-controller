"""Registration preflight for the KL-off (beta=0) RL-Zero fp32 stop-turn GRPO run (run with pytest from this directory)."""
import hashlib, json, os, py_compile, subprocess
from pathlib import Path

P = Path(__file__).parent
SRC = P.parent / 'stopturn4096-fp32-v5p64-20261001'          # RL-Zero (beta 0.05): the recipe this run copies
BUDGET = P.parent / 'budget-rerun-fp32-v5p64-20261012'      # code template (RL-Zero recipe + budget hooks)
SFT160 = P.parent / 'sft160-rlvr-beta0-v5p32-20261003'      # topology-generic layouts (v5p-32, v6e-32)
R1 = P.parent / 'rlzero-beta0-fp32-20261016'                # replicate of this run (same recipe and seed)
PLAN = json.loads((P / 'plan.json').read_text())
REQUIRED = ['plan.json', 'publish_checkpoint.py', 'recipe-files.json', 'layouts.py', 'gemma_production_entry_20260919.py',
            'gemma_shard_input_fix.py', 'budget_metrics.py', 'gemma_grpo_budget.py', 'prepare_and_run.sh', 'exec_plan.py',
            'materialize.py', 'tracked_entry.py', 'regional_restore.py', 'source.tar.gz', 'deployment.tar',
            '../regional_plan.py', '../regional_restore.py', '../tpu_inference-0.0.0.post2.tar.gz', '../runtime_patch.py',
            '../host_offload.py', '../memory_diagnostic.py']
IDS = {'run_name', 'base_output_directory', 'wandb_run_name'}
# Layout keys are rewritten per TPU by layouts.apply; the user-approved recipe changes are listed explicitly.
CHANGED = {'rl.grpo_beta': (None, '0.0'), 'checkpoint_period': ('25', '5'),
           'num_batches': ('233', '234')}   # RL-Zero first pass used 233 then resumed with 234; the budget template uses 234


def args(plan):
    return dict(a.split('=', 1) for a in plan['command'][3:] if '=' in a)


def test_required_files():
    assert [r for r in REQUIRED if not (P / r).exists()] == []


def test_entry_hash_paths_and_hooks():
    entry = (P / 'gemma_production_entry_20260919.py').read_text()
    assert hashlib.sha256(entry.encode()).hexdigest() == PLAN['entry_sha256']
    assert PLAN['command'][2] == str(P / 'gemma_production_entry_20260919.py')
    text = (P / 'prepare_and_run.sh').read_text() + (P / 'controller.py').read_text()
    for other in (SRC.name, BUDGET.name, SFT160.name, R1.name, 'gemma-grpo-stopturn4096-fp32.service', 'gemma-grpo-fp32-budget-rerun.service'):
        assert other not in text, other
    assert entry.index('gemma_grpo_budget.install(') > entry.index('rl_cluster.RLEngine.update_actor=measured') \
        and entry.index('gemma_grpo_budget.install(') < entry.index('app.run(train_rl.main)')
    assert "raise ValueError('This run requires KL beta = 0')" in entry


def test_recipe_is_rlzero_with_beta_zero():
    src, b = args(json.loads((SRC / 'plan.json').read_text())), args(PLAN)
    budget = args(json.loads((BUDGET / 'plan.json').read_text()))
    assert b['rl.grpo_beta'] == '0.0' and 'rl.grpo_beta' not in src and 'rl.grpo_beta' not in budget
    assert b['checkpoint_period'] == '5' and b['max_num_checkpoints_to_keep'] == '2'
    assert b['num_batches'] == '234' and b['learning_rate_schedule_steps'] == '233' and b['rl.num_generations'] == '8'
    assert b['weight_dtype'] == b['mu_dtype'] == b['grad_dtype'] == 'float32' and b['dtype'] == 'bfloat16' and b['batch_size'] == '32'
    keep = lambda d: {k: v for k, v in d.items() if k not in IDS | set(CHANGED)}
    assert keep(budget) == keep(b)
    # Same recipe as RL-Zero apart from the listed changes (the RL-Zero plan ran from the central base copy).
    assert {k: v for k, v in keep(src).items() if k != 'load_parameters_path'} == {k: v for k, v in keep(b).items() if k != 'load_parameters_path'}
    assert b['load_parameters_path'].endswith('/base-maxtext-24548b62-v5p16-a2/0/items')
    for f in ('recipe-files.json', 'source.tar.gz', 'gemma_split_train_step.py', 'gemma_shard_input_fix.py'):
        assert (P / f).read_bytes() == (SRC / f).read_bytes(), f
    for f in ('budget_metrics.py', 'gemma_grpo_budget.py', 'tracked_entry.py'):
        assert (P / f).read_bytes() == (BUDGET / f).read_bytes(), f


def test_rewards_in_entry():
    entry = (P / 'gemma_production_entry_20260919.py').read_text()
    assert 'reward_exact_answer=1., reward_white_space_format_match=1.,' in entry
    assert 'reward_exact_format_match=.1, reward_partial_format_match=0.,' in entry


def test_storage_region_and_no_hf():
    c = args(PLAN)
    assert PLAN['env']['TPU_ZONE'] == 'us-east5-a'
    assert c['base_output_directory'].startswith('gs://rebecca_east5/') and c['load_parameters_path'].startswith('gs://rebecca_east5/')
    assert PLAN['output_uri'] == c['base_output_directory'] and PLAN['durability']['bucket'] == 'rebecca_east5'
    assert PLAN['durability']['save_interval_optimizer_steps'] == 5
    assert PLAN['checkpoint_publication']['enabled'] is False
    assert not any(k.startswith('hf_') for k in PLAN['durability'])
    assert 'HfApi' not in (P / 'publish_checkpoint.py').read_text()
    cp = PLAN['capacity_policy']
    assert cp['explicit_nodes'] == [] and cp['explicit_nodes_approved'] is False
    assert cp['accelerators'] == ['v6e-64', 'v5p-64', 'v5p-32', 'v6e-32'] and cp['preferred'] == 'v6e-64' and cp['unvalidated_layouts'] == ['v6e-64']


def test_layouts_resolve_and_match_proven_runs():
    import importlib.util
    spec = importlib.util.spec_from_file_location('sft160_layouts', SFT160 / 'layouts.py')
    for acc, zone, workers in [x for x in (('v5p-64', 'us-east5-a', 8), ('v5p-32', 'us-east5-a', 4), ('v6e-32', 'us-east5-b', 8), ('v6e-64', 'us-east5-b', 16)) if x[0] in PLAN['capacity_policy']['accelerators']]:
        env = dict(os.environ, TPU_ACCELERATOR=acc, TPU_ZONE=zone, GEMMA_GRPO_PRODUCTION='1', TPU_WORKER_COUNT=str(workers))
        out = subprocess.run(['python3', '-c', 'import layouts,json;l=layouts.current();print(json.dumps(dict(w=l["workers"],m=l["micro"],k=layouts.kv_capacity_ok(l,l["kv_blocks"]))))'],
                             cwd=P, env=env, capture_output=True, text=True, check=True).stdout
        got = json.loads(out)
        assert got['w'] == workers and got['k'], (acc, got)
    src = (SFT160 / 'layouts.py').read_text(); mine = (P / 'layouts.py').read_text()
    assert src.split('ALL_LAYOUTS = {')[1].split('\n}')[0].replace('memory fit unverified. User 2026-10-03: SFT-80 run on the east5 v6e-32', '') \
        .split('#')[0] == mine.split('ALL_LAYOUTS = {')[1].split('\n}')[0].split('#')[0]


def test_controller_respects_other_experiments():
    t = (P / 'controller.py').read_text()
    assert "if reserved_elsewhere(rid,n['acceleratorType'],n['name']):return" in t
    assert "not (r['experiment_id'] in KP.RUNS and r['experiment_id']!=E)" in t   # never fence the sibling's claim (review 2026-10-20)
    assert "restore_step=restore_baseline(resolved)" in t and "if any(rcs) or any(w['active'] for w in observe(a)):" in t
    assert "status('PENDING_CAPACITY',reason='Resource became assigned to another experiment before claim');return" in t
    # Only the sibling KL-off run's slices may be taken over (kloff_priority.may_borrow); never another experiment's.
    assert t.count('.remove(rid)') == 1 and "not KP.may_borrow(E,other['id'],n['acceleratorType'],n['name'])" in t
    assert "others=[x for x in [owner]+assigned+central if x and x!=E and x not in LENDEES and not KP.may_borrow(E,x,accelerator,node_name)]" in t
    assert "LENDEES={'gemma4-base-sampling-gsm8k-east5-helper-20261020'}" in t   # only the sampling helper, which yields on demand
    k = (P.parent / 'kloff_priority.py').read_text()
    assert "RUNS = {'gemma4-26b-a4b-gsm8k-grpo-rlzero-beta0-fp32-20261016'" in k and "owner in RUNS" in k
    assert "_placement(owner) in (node_name" in k and "disabled_layouts" in k


def test_sources_compile():
    for f in ('controller.py', 'gemma_production_entry_20260919.py', 'layouts.py', 'exec_plan.py', 'tracked_entry.py',
              'budget_metrics.py', 'gemma_grpo_budget.py', 'publish_checkpoint.py'):
        py_compile.compile(str(P / f), doraise=True)


def test_budget_modules_match_tested_copies():
    instr = Path('/home/rebecca/gsm8k-budget-metrics-20261012/instrumentation')
    for f in ('budget_metrics.py', 'gemma_grpo_budget.py'):
        assert (P / f).read_bytes() == (instr / f).read_bytes(), f


def test_replicate_identical_to_r1():
    r1 = json.loads((R1 / 'plan.json').read_text())
    a, b = args(r1), args(PLAN)
    assert {k: v for k, v in a.items() if k not in IDS} == {k: v for k, v in b.items() if k not in IDS}
    assert PLAN['entry_sha256'] == r1['entry_sha256'] and PLAN['env']['JOB_ID'] != r1['env']['JOB_ID']
    for f in ('gemma_production_entry_20260919.py', 'layouts.py', 'controller.py', 'recipe-files.json', 'source.tar.gz', 'budget_metrics.py'):
        assert (P / f).read_bytes() == (R1 / f).read_bytes(), f
