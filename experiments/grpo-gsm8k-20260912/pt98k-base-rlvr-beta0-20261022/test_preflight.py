"""Registration preflight of a PostTraining9.8k SFT -> RLVR (beta 0) run (pytest from the run directory; stdlib only).

Identical in both run directories (run A = start SFT update 309, run B = start SFT update 103).
"""
import hashlib, json, os, py_compile, subprocess
from pathlib import Path

P = Path(__file__).parent
G = P.parent
COMMON = G / 'pt98k-rlvr-20261020'
GSM8K = G / 'sft80-rlvr-beta0-v5p64-20261004'   # the GSM8K SFT -> RLVR beta-0 continuation this recipe mirrors
R2 = G / 'rlzero-beta0-fp32-r2-20261019'       # latest controller/runtime lineage
A, B, C3 = G / 'pt98k-sft309-rlvr-beta0-20261020', G / 'pt98k-sft103-rlvr-beta0-20261020', G / 'pt98k-base-rlvr-beta0-20261022'
RUN_DIRS = {'A': A, 'B': B, 'C': C3}
STEPS = {'A': 309, 'B': 515, 'C': 618}   # SFT updates before RL + RL steps = 618 in every arm
POOL_ORDER = ['v5p-64', 'v6e-64', 'v6e-32', 'v5p-32']   # shared us-east5 pool (user 2026-10-22): every run may use every slot type
ACCELERATORS = {'A': POOL_ORDER, 'B': POOL_ORDER, 'C': POOL_ORDER}
UNVALIDATED = ['v6e-32', 'v5p-32', 'v6e-64']
PLAN = json.loads((P / 'plan.json').read_text())
RUN = PLAN['run']
REQUIRED = ['plan.json', 'publish_checkpoint.py', 'recipe-files.json', 'layouts.py', 'gemma_production_entry_20260919.py',
            'gemma_shard_input_fix.py', 'budget_metrics.py', 'gemma_grpo_budget.py', 'prepare_and_run.sh', 'exec_plan.py',
            'materialize.py', 'tracked_entry.py', 'source.tar.gz', 'controller.py', 'pt98k_reward.py', 'pt98k_process_data.py',
            'pt98k_runtime.py', 'answers.py', 'data/train.parquet', 'data/step-blocks.json', 'data/manifest.json', 'compile_cache.py',
            '../tpu_inference-0.0.0.post2.tar.gz', '../runtime_patch.py', '../host_offload.py', '../memory_diagnostic.py']
SHARED = ['gemma_bounded_init.py', 'gemma_direct_sync_guard.py', 'gemma_intermediate_cache.py', 'gemma_production_entry_20260919.py',
          'gemma_production_kernel_contract.py', 'gemma_production_safe_transfer.py', 'gemma_rollout_audit.py',
          'gemma_rollout_ownership.py', 'gemma_serial_residency.py', 'gemma_shard_input_fix.py', 'gemma_split_train_step.py',
          'memory_diagnostic.py', 'memory_kind_transfer.py', 'budget_metrics.py', 'gemma_grpo_budget.py', 'tracked_entry.py',
          'exec_plan.py', 'materialize.py', 'publish_checkpoint.py', 'source.tar.gz', 'recipe-files.json', 'layouts.py',
          'controller.py', 'test_preflight.py', 'test_runtime.py', 'test_controller_recovery.py', 'pt98k_reward.py',
          'pt98k_process_data.py', 'pt98k_runtime.py', 'answers.py', 'compile_cache.py', 'test_compile_cache.py']
IDS = {'run_name', 'base_output_directory', 'wandb_run_name', 'hf_train_files', 'dataset_processor_path', 'reward_functions_path',
       'load_parameters_path', 'num_batches', 'learning_rate_schedule_steps',
       'checkpoint_period'}   # per-run cadence since 2026-10-22 (user: "Per-run to meet 15 min")


def args(plan):
    return dict(a.split('=', 1) for a in plan['command'][4:] if '=' in a)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_required_files():
    assert [r for r in REQUIRED if not (P / r).exists()] == []


def test_runs_share_code_and_differ_only_in_run_settings():
    plans = {r: json.loads((d / 'plan.json').read_text()) for r, d in RUN_DIRS.items()}
    for r, d in RUN_DIRS.items():
        for f in SHARED:
            assert (A / f).read_bytes() == (d / f).read_bytes(), (r, f)
        p = plans[r]
        assert {k: v for k, v in args(plans['A']).items() if k not in IDS} == {k: v for k, v in args(p).items() if k not in IDS}, r
        assert p['total_steps'] == STEPS[r] and p['init_checkpoint']['sft_update'] + p['total_steps'] == 618, r
        assert p['entry_sha256'] == plans['A']['entry_sha256'] and p['queue'] is None, r   # 2026-10-22: all runs in parallel
        assert p['capacity_policy']['accelerators'] == ACCELERATORS[r] and p['capacity_policy']['unvalidated_layouts'] == UNVALIDATED, r
        assert sorted(p['siblings']) == sorted(str(x) for k, x in RUN_DIRS.items() if k != r), r
        assert (A / 'prepare_and_run.sh').read_text().replace(A.name, d.name) == (d / 'prepare_and_run.sh').read_text(), r
    assert len({p['job_id'] for p in plans.values()}) == len({p['experiment_id'] for p in plans.values()}) == len({p['resource_id'] for p in plans.values()}) == 3


def test_entry_hash_paths_and_guards():
    entry = (P / 'gemma_production_entry_20260919.py').read_text()
    assert sha(P / 'gemma_production_entry_20260919.py') == PLAN['entry_sha256']
    assert PLAN['command'][2] == str(P / 'gemma_production_entry_20260919.py')
    assert "raise ValueError('This run requires KL beta = 0')" in entry
    assert 'DATA_ORDER_GUARD' in (P / 'pt98k_runtime.py').read_text() and 'def keep_order(self,*a,**k):return self' in entry
    assert 'guard.observe(expected,' in entry and 'guard.assert_advanced(before,step)' in entry
    assert 'pt98k_runtime.sync_restored_policy(' in entry and 'rl_learner.RLLearner.__init__=restored_policy' in entry
    assert entry.index('gemma_grpo_budget.install(') < entry.index('app.run(train_rl.main)')
    sh = (P / 'prepare_and_run.sh').read_text()
    assert f'adapter=$root/{P.name}' in sh and 'commit_timestamp_nsecs' in sh and 'regional_restore' not in sh
    for other in ('/rlzero-beta0', '/sft80-rlvr', 'gsm8k-grpo-maxtext-tunix', 'kloff_priority'):   # no other run's paths or project
        assert other not in sh and other not in (P / 'controller.py').read_text(), other


def test_recipe_mirrors_gsm8k_continuation():
    g, b = args(json.loads((GSM8K / 'plan.json').read_text())), args(PLAN)
    changed = {'max_prefill_predict_length': ('256', '2048'), 'max_target_length': ('4096', '8192'),
               'train_micro_batch_size': ('8', '4'), 'vllm_num_gpu_blocks_override': ('640', '36864'),
               'max_num_checkpoints_to_keep': ('2', '100000'), 'wandb_project_name': ('gsm8k-grpo-maxtext-tunix', 'gemma4-posttraining98k-sft')}
    added = {'num_epoch': '1', 'rl.num_iterations': '1', 'reward_functions': 'pt98k_correctness,pt98k_format',
             'kv_cache_buffer': '256', 'enable_prefix_caching': 'false'}
    for k, (old, new) in changed.items():
        assert (g.get(k), b.get(k)) == (old, new), k
    for k, v in added.items():
        assert k not in g and b[k] == v, k
    same = {k: v for k, v in g.items() if k not in IDS | set(changed)}
    assert same == {k: v for k, v in b.items() if k in same}, 'recipe drift from the GSM8K continuation'
    assert b['rl.grpo_beta'] == '0.0' and b['rl.num_generations'] == '8' and b['batch_size'] == '32'
    assert b['checkpoint_period'] == str(PLAN['checkpoint_period']) == {'A': '1', 'B': '2', 'C': '1'}[RUN]
    sv = PLAN['durability']['save_interval']
    assert sv['steps'] == PLAN['checkpoint_period'] and sv['destination'] == PLAN['checkpoint_root'] and sv['approval']['date'] == '2026-10-22'
    assert b['weight_dtype'] == b['mu_dtype'] == b['grad_dtype'] == 'float32' and b['dtype'] == 'bfloat16'
    assert b['num_batches'] == b['learning_rate_schedule_steps'] == str(PLAN['total_steps'])
    common = json.loads((P / 'recipe-files.json').read_text())
    gsm = json.loads((GSM8K / 'recipe-files.json').read_text())
    assert {k: v for k, v in common.items() if k in gsm} == gsm   # the GSM8K common recipe (lr 5e-7, adam, sampling) unchanged
    yml = common['src/maxtext/configs/post_train/rl_pt98k_gemma4_26b_a4b_sft_start.yml']
    assert 'base_config: "rl_gsm8k_gemma4_26b_a4b_common.yml"' in yml and PLAN['command'][3].endswith('rl_pt98k_gemma4_26b_a4b_sft_start.yml')
    o = PLAN['optimizer']
    assert (o['learning_rate'], o['adam_b2'], o['warmup_steps_fraction'], o['learning_rate_final_fraction']) == (5e-7, 0.99, 0.03, 0.1)
    assert 'learning_rate: 5.0e-7' in gsm['src/maxtext/configs/post_train/rl_gsm8k_gemma4_26b_a4b_common.yml']


def test_chat_template_is_the_sfts():
    common = json.loads((P / 'recipe-files.json').read_text())
    tpl = json.loads(common['src/maxtext/examples/chat_templates/gemma4_26b_gsm8k_sft_chat_template.json'])['chat_template']
    sft = Path('/home/rebecca/repo/sft-rl-code-gemma4-pt98k/experiments/gemma4-26b-a4b/posttraining98k-sft/worker/chat-template.jinja')
    assert tpl.rstrip('\n') == sft.read_text().rstrip('\n')
    import importlib.util
    spec = importlib.util.spec_from_file_location('proc', P / 'pt98k_process_data.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    assert m.render('Q?') == '<bos><|turn>user\nQ?<turn|>\n<|turn>model\n'


def test_data_sequence_matches_the_sft_order():
    m = json.loads((P / 'data/manifest.json').read_text())
    v = json.loads((COMMON / 'data/order-verification.json').read_text())
    assert v['verified'] and all(x['residual_values'] == [131072] for x in v['logs'].values())
    assert v['logs']['production']['microbatches'] == 1236 and v['logs']['regen309']['microbatches'] == 618
    assert v['order_sha256'] == m['sft_order_sha256'] == sha(COMMON / 'data/sft-order.json')
    assert sha(P / 'data/train.parquet') == m['parquet_sha256'] == PLAN['data']['sha256']
    blocks = json.loads((P / 'data/step-blocks.json').read_text())
    assert hashlib.sha256(json.dumps(blocks).encode()).hexdigest() == m['step_blocks_sha256'] == PLAN['data']['step_blocks_sha256']
    order = json.loads((COMMON / 'data/sft-order.json').read_text())['global_order']
    start = PLAN['init_checkpoint']['sft_update']
    assert len(blocks) == PLAN['total_steps'] == 618 - start
    for k, block in enumerate(blocks, 1):
        assert block == sorted(order[(start + k - 1) * 32:(start + k) * 32]), k
    if RUN == 'A':
        assert sorted(i for b in blocks for i in b) == list(range(9888))   # exactly epoch 2 (the seed-43 shuffle)
    elif RUN == 'B':
        assert m['prompts'] == 515 * 32 and m['sft_updates'] == [104, 618]
    else:   # C: both epochs, every row exactly twice, in the SFT's order
        assert m['prompts'] == 618 * 32 and m['sft_updates'] == [1, 618]
        assert sorted(i for b in blocks for i in b) == sorted(list(range(9888)) * 2)
    p = json.loads((COMMON / 'data/prompt-lengths.json').read_text())
    assert p['over_slot'] == 0 and p['filter_tokens_max'] <= 2048 == PLAN['prompt']['prompt_slot']


def test_reward_is_the_eval_grader():
    assert sha(P / 'answers.py') == PLAN['reward']['answers_sha256'] == sha('/home/rebecca/gemma4-posttraining98k-sft-20261020/eval/inputs/answers.py')
    assert sha(P / 'pt98k_reward.py') == sha(COMMON / 'reward/pt98k_reward.py')
    c = json.loads((COMMON / 'data/sft-target-reward-check.json').read_text())
    assert c['rows'] == c['full_reward'] == 9888 and c['correct_reference_only'] == 9885
    text = (P / 'pt98k_reward.py').read_text()
    assert 'CORRECT_REWARD = 1.0' in text and 'FORMAT_REWARD = 0.1' in text
    assert PLAN['reward']['functions'] == ['pt98k_correctness', 'pt98k_format']


def test_start_checkpoint_tree_and_commit():
    ev = COMMON / 'data/checkpoint-evidence'
    init = PLAN['init_checkpoint']
    if init['kind'] == 'base':   # run C: the base the SFT started from, loaded by the GSM8K RL-Zero runs from the same path
        meta = json.loads((ev / 'base-24548b62-CHECKPOINT_METADATA.json').read_text())
        assert meta['commit_timestamp_nsecs'] and 'items' in meta['item_handlers']
        rlzero = args(json.loads((G / 'rlzero-beta0-fp32-20261016/plan.json').read_text()))
        assert args(PLAN)['load_parameters_path'] == init['model_params'] == rlzero['load_parameters_path']
        assert init['commit_metadata'] == init['model_params'].removesuffix('/items') + '/_CHECKPOINT_METADATA'
        return
    name = {309: 'pt98k-regen309-618', 103: 'pt98k-regen309-206'}[init['sft_update']]
    meta = json.loads((ev / f'{name}-CHECKPOINT_METADATA.json').read_text())
    assert meta['commit_timestamp_nsecs'] and {'model_params', 'optimizer_state'} <= set(meta['item_handlers'])
    mine = json.loads((ev / f'{name}-model_params-METADATA.json').read_text())['tree_metadata']
    gsm = json.loads((ev / 'gsm8k-sft80-model_params-METADATA.json').read_text())['tree_metadata']
    assert set(mine) == set(gsm) and len(mine) == 879   # the tree the GSM8K RLVR loaded via .../checkpoints/80/model_params
    trainer_step = init['sft_trainer_step']
    assert args(PLAN)['load_parameters_path'] == init['model_params'] == f'gs://rebecca_east5/gemma4-posttraining98k-sft/gemma4-26b-a4b-pt98k-sft-r1-regen309/checkpoints/{trainer_step}/model_params'
    assert init['commit_metadata'] == init['model_params'].removesuffix('/model_params') + '/_CHECKPOINT_METADATA'
    assert trainer_step == 2 * init['sft_update']


def test_layout_and_kv_sizing():
    expected = {'v5p-64': ('us-east5-a', dict(w=8, m=4, acc=8, g=4, k=True, short=False), 33791),
                'v6e-32': ('us-east5-b', dict(w=8, m=1, acc=32, g=4, k=True, short=False), 1055),
                'v5p-32': ('us-east5-a', dict(w=4, m=2, acc=16, g=2, k=True, short=False), 16895),
                'v6e-64': ('us-east5-b', dict(w=16, m=2, acc=16, g=8, k=True, short=False), 1583)}
    assert sorted(PLAN['capacity_policy']['accelerators']) == sorted(expected)
    for acc in PLAN['capacity_policy']['accelerators']:
        zone, want, short = expected[acc]
        env = dict(os.environ, TPU_ACCELERATOR=acc, TPU_ZONE=zone, GEMMA_GRPO_PRODUCTION='1', TPU_WORKER_COUNT=str(want['w']))
        out = subprocess.run(['python3', '-c', 'import layouts,json;l=layouts.current();print(json.dumps(dict(w=l["workers"],m=l["micro"],acc=layouts.grad_accumulation(l),'
                              'g=layouts.attention_groups(l),k=layouts.kv_capacity_ok(l,l["kv_blocks"]),short=layouts.kv_capacity_ok(l,%d))))' % short],
                             cwd=P, env=env, capture_output=True, text=True, check=True).stdout
        assert json.loads(out) == want, acc
    import importlib.util
    spec = importlib.util.spec_from_file_location('lay', P / 'layouts.py'); lay = importlib.util.module_from_spec(spec); spec.loader.exec_module(lay)
    v6 = lay.ALL_LAYOUTS['v6e-32']
    assert (v6['fsdp'], v6['context_parallel'], v6['micro'], v6['max_num_seqs'], v6['block_tokens'], v6['long_context_cache']) == (8, 2, 1, 4, 128, True)
    assert v6['fsdp'] * v6['context_parallel'] * 2 == 32 and (v6['micro'] * 8) % v6['fsdp'] == 0   # covers 32 chips; 8 samples split evenly
    for name, mesh in (('v5p-32', (8, 1, 2, 16, 16, False)), ('v6e-64', (16, 2, 2, 3, 128, True))):
        l = lay.ALL_LAYOUTS[name]
        assert (l['fsdp'], l['context_parallel'], l['micro'], l['max_num_seqs'], l['block_tokens'], l['long_context_cache']) == mesh, name
        assert l['fsdp'] * l['context_parallel'] * 2 == lay.devices(l) and (l['micro'] * 8) % l['fsdp'] == 0, name   # covers the slice
        assert lay.devices(l) // 2 in (8, 32), name   # rollout EP the kernel contract allows
    assert PLAN['resource_id'] and PLAN['capacity_policy']['zones'] == {'v5p-64': 'us-east5-a', 'v6e-32': 'us-east5-b', 'v5p-32': 'us-east5-a', 'v6e-64': 'us-east5-b'}


def test_shared_pool_definition():
    pool = json.loads((COMMON / 'pool.json').read_text())
    # 2026-10-22: the OpenR1-Math SFT joined at top priority (user: "Join pool first (SFT > A > B > C)").
    assert pool['region'] == 'us-east5' and pool['priority'] == ['SFT', 'A', 'B', 'C'] and RUN in pool['runs']
    rlvr = {r: x for r, x in pool['runs'].items() if r in RUN_DIRS}
    assert {r: Path(x['dir']) for r, x in rlvr.items()} == RUN_DIRS
    assert {r: x['experiment'] for r, x in rlvr.items()} == {r: json.loads((d / 'plan.json').read_text())['experiment_id'] for r, d in RUN_DIRS.items()}
    assert {r: x['unit'] for r, x in rlvr.items()} == {r: json.loads((d / 'plan.json').read_text())['controller_unit'] for r, d in RUN_DIRS.items()}
    sft = pool['runs']['SFT']
    assert sft['experiment'] == 'gemma4-26b-a4b-openr1-math-sft-20261022' and sft['unit'] == 'gemma4-openr1-math-sft-supervisor.service'
    members = pool['members']
    assert len(members) == len(set(members)) == 16 and set(pool['nominal_owner']) == set(members)
    assert set(pool['nominal_owner'].values()) <= set(pool['runs']) and not any('europe' in m for m in members)


def test_storage_region_and_no_hf():
    c = args(PLAN)
    assert PLAN['env']['TPU_ZONE'] == 'us-east5-a' and PLAN['env']['WANDB_ENTITY'] == 'yec01764'
    assert c['base_output_directory'].startswith('gs://rebecca_east5/') and c['load_parameters_path'].startswith('gs://rebecca_east5/')
    assert PLAN['output_uri'] == c['base_output_directory'] and PLAN['durability']['bucket'] == 'rebecca_east5'
    assert PLAN['checkpoint_root'] == c['base_output_directory'] + '/' + c['run_name'] + '/checkpoints/actor'
    assert PLAN['checkpoint_publication']['enabled'] is False and not any(k.startswith('hf_') for k in PLAN['durability'])
    assert 'HfApi' not in (P / 'publish_checkpoint.py').read_text()
    t = (P / 'controller.py').read_text()
    assert 'huggingface' not in t.lower() and "'rm'" not in t and 'storage rm' not in t
    # Deletion exists only in delete_checkpoint (user-approved retention, 2026-10-21) and strip_optimizer_state (weights-only
    # milestones, user 2026-10-23), both scoped to this experiment's prefix.
    body = t[t.index('def delete_checkpoint('):t.index('def verify_restore(')]
    strip = t[t.index('def strip_optimizer_state('):t.index('def delete_checkpoint(')]
    assert body.count('.delete(') == 2 and strip.count('.delete(') == 1 and t.count('.delete(') == 3
    assert "if not root.startswith(RETENTION_SCOPE)" in strip and "/optimizer_state/'" in strip
    assert "RETENTION_SCOPE='gs://rebecca_east5/gemma4-posttraining98k-rlvr/'" in t
    r = PLAN['durability']['retention']
    assert (r['policy'], r['keep_latest'], r['keep_every']) == ('LATEST2_EVERY50_VERIFIED_PINNED', 2, 50) and r['deletes_approved']['date'] == '2026-10-21'
    assert r['latest2_decision']['date'] == '2026-10-25'
    assert r['milestone_weights_only'] is True and r['milestone_weights_only_decision']['date'] == '2026-10-23'


def test_controller_respects_other_experiments():
    t = (P / 'controller.py').read_text()
    assert ' if reserved_elsewhere(rid):return' in t
    assert "status('PENDING_CAPACITY',reason='Resource became assigned to another experiment before claim');return" in t
    assert t.count('.remove(RID)') == 1 and "e['id']==q['after_experiment']" in t   # only run A's assignment ever moves, to run B
    assert " if STATE.get('phase')=='TRAINING_COMPLETE':   # completed work is never restarted\n  with pool_lock():write_intent()\n  return 300" in t
    assert "if life!='ACTIVE':status('HELD'" in t and "'pt98k_runtime.py'" in t
    # A worker counts as exited only on positive unit state, seen twice >= 30 s apart; probe errors are not exits.
    assert "out['exited']=s in ('inactive','failed')" in t and "status('CONFIRMING_EXIT'" in t and "status('OBSERVATION_UNAVAILABLE'" in t
    assert "if any(not w['active'] for w in workers)" not in t and "is-active" not in t


def test_sources_compile():
    for f in ('controller.py', 'gemma_production_entry_20260919.py', 'layouts.py', 'exec_plan.py', 'tracked_entry.py',
              'budget_metrics.py', 'gemma_grpo_budget.py', 'publish_checkpoint.py', 'pt98k_reward.py', 'pt98k_process_data.py',
              'pt98k_runtime.py', 'compile_cache.py', 'gemma_bounded_init.py'):
        py_compile.compile(str(P / f), doraise=True)
    # gemma_split_train_step.py diverged from r2 on 2026-10-22 (optimizer offload for the v6e layouts at 8192 tokens).
    for f in ('gemma_shard_input_fix.py', 'gemma_serial_residency.py', 'source.tar.gz', 'tracked_entry.py'):
        assert (P / f).read_bytes() == (R2 / f).read_bytes(), f


def test_unit_file():
    unit = Path('/home/rebecca/.config/systemd/user') / PLAN['controller_unit']
    text = unit.read_text()
    assert f'ExecStart=/home/rebecca/.venvs/jobman-v4/bin/python -u {P}/controller.py' in text
    assert 'RestartPreventExitStatus=78' in text and 'Restart=on-failure' in text


def test_cold_start_cut_is_wired():
    """2026-10-22 cold-start cut: compile cache restored before the ready barrier; fast init armed only after the
    direct-sync coverage guard (the rollout fast path relies on it)."""
    run = (P / 'prepare_and_run.sh').read_text()
    assert 0 < run.index('compile_cache.py" prepare') < run.index("<<'PYREADY'") < run.index('exec_plan.py')
    entry = (P / 'gemma_production_entry_20260919.py').read_text()
    assert 0 < entry.index('gemma_bounded_init.install()') < entry.index('gemma_direct_sync_guard.install()') < entry.index('gemma_bounded_init.install_rollout()')
    # beta 0: no reference model (tunix computes reference log-probs only when beta != 0); validate_config enforces beta 0.
    assert entry.index('from maxtext.trainers.post_train.rl import train_rl') < entry.index('gemma_bounded_init.install_no_reference()')
    assert "if config['rl'].get('grpo_beta') != 0.0:" in entry
    cc = (P / 'compile_cache.py').read_text()
    assert "BUCKET = 'rebecca_east5'" in cc and 'if_generation_match=0' in cc and 'list_blobs' not in cc and 'huggingface' not in cc.lower()


def test_v6e_layouts_keep_adam_on_host_during_accumulation():
    """2026-10-22 A b273233167df: 'jit_accumulate' needed 19.56G with 16.51G free on the v6e-32 at 8192 tokens."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('lay', P / 'layouts.py'); lay = importlib.util.module_from_spec(spec); spec.loader.exec_module(lay)
    assert {a for a, l in lay.ALL_LAYOUTS.items() if l.get('offload_optimizer_for_accumulate')} == {'v6e-32', 'v6e-64'}
    split = (P / 'gemma_split_train_step.py').read_text()
    body = split[split.index('    def step(inputs,is_update_step):'):]
    assert body.index("move_optimizer(trainer,optimizer_shardings,'pinned_host')") < body.index('accumulate(trainer.model')
    assert body.index("move_optimizer(trainer,optimizer_shardings,'device')") < body.index('apply_updates(trainer.model')
    # tunix calls update_actor per microbatch: recover only at the end of the global step (sync_weights), never per call.
    entry = (P / 'gemma_production_entry_20260919.py').read_text()
    measured = entry[entry.index('    def measured(self,*args,**kwargs):'):entry.index('    rl_cluster.RLEngine.update_actor=measured')]
    assert 'ensure_optimizer_on_device' not in measured
    assert entry.index('gemma_serial_residency.install(') < entry.index('def optimizer_on_device_at_step_end') < entry.index('rl_cluster.RLEngine.sync_weights=optimizer_on_device_at_step_end')
