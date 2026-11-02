"""Registration preflight for the instrumented fp32 stop-turn GRPO budget re-run (run with pytest from this directory)."""
import hashlib, json, os, py_compile, subprocess
from pathlib import Path

P = Path(__file__).parent
SRC = P.parent / 'stopturn4096-fp32-v5p64-20261001'
PLAN = json.loads((P / 'plan.json').read_text())
REQUIRED = ['plan.json', 'publish_checkpoint.py', 'recipe-files.json', 'layouts.py', 'gemma_production_entry_20260919.py',
            'gemma_shard_input_fix.py', 'budget_metrics.py', 'gemma_grpo_budget.py', 'prepare_and_run.sh', 'exec_plan.py',
            'materialize.py', 'tracked_entry.py', 'regional_restore.py', 'maxtext_source.py', 'maxtext-source-manifest.json',
            '../regional_plan.py', '../regional_restore.py', '../tpu_inference-0.0.0.post2.tar.gz', '../runtime_patch.py',
            '../host_offload.py', '../memory_diagnostic.py']
IDS = {'run_name', 'base_output_directory', 'wandb_run_name'}


def args(plan):
    return dict(a.split('=', 1) for a in plan['command'][3:] if '=' in a)


def test_required_files():
    assert [r for r in REQUIRED if not (P / r).exists()] == []


def test_entry_hash_paths_and_hook_order():
    entry = (P / 'gemma_production_entry_20260919.py').read_text()
    assert hashlib.sha256(entry.encode()).hexdigest() == PLAN['entry_sha256']
    # The unit runs controller.py as ~/<grpo>/<run>/controller.py; pytest resolves a symlinked ~/<grpo> (vis-della) to its real folder
    run = Path.home() / P.parent.name / P.name
    assert run.resolve() == P.resolve()
    assert PLAN['command'][2] == str(Path('/home') / 'rebecca' / run.relative_to(Path.home()) / 'gemma_production_entry_20260919.py')  # TPU path
    text = (P / 'prepare_and_run.sh').read_text() + (P / 'controller.py').read_text()
    assert SRC.name not in text and 'gemma-grpo-stopturn4096-fp32.service' not in text
    assert entry.index('gemma_grpo_budget.install(') > entry.index('rl_cluster.RLEngine.update_actor=measured') \
        and entry.index('gemma_grpo_budget.install(') < entry.index('app.run(train_rl.main)')


def test_recipe_identical_to_source_except_ids():
    src = json.loads((SRC / 'plan.json').read_text())
    a, b = args(src), args(PLAN)
    assert {k: v for k, v in a.items() if k not in IDS} == {k: v for k, v in b.items() if k not in IDS}
    assert b['num_batches'] == '234' and b['learning_rate_schedule_steps'] == '233' and b['rl.num_generations'] == '8'
    assert b['weight_dtype'] == b['mu_dtype'] == b['grad_dtype'] == 'float32' and b['batch_size'] == '32'
    assert b['checkpoint_period'] == '25'
    for f in ('recipe-files.json', 'layouts.py', 'gemma_split_train_step.py', 'gemma_shard_input_fix.py'):
        assert (P / f).read_bytes() == (SRC / f).read_bytes(), f



def test_maxtext_source_is_pinned():
    """MaxText comes from its public commit plus maxtext-overlay/ (2026-11-02), byte-for-byte the source run's source.tar.gz."""
    import tarfile
    m = json.loads((P / 'maxtext-source-manifest.json').read_text())
    assert m['commit'] == 'cc79eb8b0172849875f9dd767946113dc9c40d28' and m['commit'] in m['archive']
    assert m['archive'].startswith('https://github.com/AI-Hypercomputer/maxtext/archive/')
    overlay = {r: s for r, s in m['files'].items() if s['source'] == 'overlay'}
    assert sorted(str(f.relative_to(P / 'maxtext-overlay')) for f in (P / 'maxtext-overlay').rglob('*') if f.is_file()) == sorted(overlay)
    for rel, spec in overlay.items():
        assert hashlib.sha256((P / 'maxtext-overlay' / rel).read_bytes()).hexdigest() == spec['sha256'], rel
    old = SRC / 'source.tar.gz'
    if old.exists():  # on the old controller: the manifest is exactly the tarball the recipe was run with
        assert hashlib.sha256(old.read_bytes()).hexdigest() == m['replaces']['sha256']
        with tarfile.open(old) as t:
            files = {x.name: (hashlib.sha256(t.extractfile(x).read()).hexdigest(), x.mode) for x in t.getmembers() if x.isfile()}
        assert files == {r: (s['sha256'], s['mode']) for r, s in m['files'].items()}
    assert '"$adapter/maxtext_source.py"' in (P / 'prepare_and_run.sh').read_text() and 'source.tar.gz' not in (P / 'prepare_and_run.sh').read_text()


def test_storage_region_and_no_hf():
    c = args(PLAN)
    assert PLAN['env']['TPU_ZONE'] == 'us-east5-a'
    assert c['base_output_directory'].startswith('gs://rebecca_east5/') and c['load_parameters_path'].startswith('gs://rebecca_east5/')
    assert PLAN['output_uri'] == c['base_output_directory']
    assert PLAN['checkpoint_publication']['enabled'] is False
    assert not any(k.startswith('hf_') for k in PLAN['durability'])
    assert 'HfApi' not in (P / 'publish_checkpoint.py').read_text()
    cp = PLAN['capacity_policy']
    assert cp['explicit_nodes'] == [] and cp['explicit_nodes_approved'] is False and cp['accelerator'] == 'v5p-64'


def test_layout_resolves():
    env = dict(os.environ, TPU_ACCELERATOR='v5p-64', TPU_ZONE=PLAN['env']['TPU_ZONE'], GEMMA_GRPO_PRODUCTION='1',
               TPU_WORKER_COUNT=PLAN['env']['TPU_WORKER_COUNT'])
    out = subprocess.run(['python3', '-c', 'import layouts,json;l=layouts.current();print(json.dumps(sorted(layouts.LAYOUTS)))'],
                         cwd=P, env=env, capture_output=True, text=True, check=True).stdout
    assert 'v5p-64' in json.loads(out)


def test_sources_compile():
    for f in ('controller.py', 'gemma_production_entry_20260919.py', 'layouts.py', 'exec_plan.py', 'tracked_entry.py',
              'budget_metrics.py', 'gemma_grpo_budget.py', 'publish_checkpoint.py'):
        py_compile.compile(str(P / f), doraise=True)


def test_budget_modules_match_tested_copies():
    instr = Path('/home/rebecca/gsm8k-budget-metrics-20261012/instrumentation')
    for f in ('budget_metrics.py', 'gemma_grpo_budget.py'):
        assert (P / f).read_bytes() == (instr / f).read_bytes(), f
