from pathlib import Path
p=Path('/home/rebecca/controller/four-experiments-20260905/board_activity_observer.py');s=p.read_text();backup=Path(__file__).parent/'board_activity_observer.before.py'
if not backup.exists():backup.write_text(s)
anchor="    if experiment == 'gemma4-cot6144-v6e8-parallel-restore-test-20260918':"
insert='''    if experiment == 'gemma4-eval-minishards-20260919':
        detail = json.loads(run.get('detail') or '{}');root = detail.get('root', '')
        if (identity.get('project') != 'vision-mix' or identity.get('zone') != 'europe-west4-a'
                or identity.get('accelerator') != 'v6e-8' or run.get('tpu_name') != identity.get('tpu_name')
                or not re.fullmatch(r'/home/rebecca/gemma4-eval-minishards-20260919/workers/[0-9a-f]{16}', root)):
            raise ValueError('Gemma minishard placement/tracking mismatch')
        return dict(common, kind='gemma_minishards', root=root, tpu_name=identity['tpu_name'],
                    job_id=experiment, created_at=run['created_at'])
    if (experiment == 'gemma4-26b-a4b-gsm8k-grpo-base-start-20260912-r1'
            and identity.get('accelerator') == 'v6e-16'):
        tracking=json.loads(run.get('detail') or '{}').get('tracking', {})
        if tracking.get('root') == '/home/rebecca/grpo-gsm8k-20260912/v6e16-production-20260919':
            if (identity.get('project') != 'vision-mix' or identity.get('zone') != 'europe-west4-a'
                    or run.get('tpu_name') != identity.get('tpu_name')
                    or tracking.get('job_id') != 'gemma4-base-grpo-v6e16-production-20260919-r1'
                    or tracking.get('total_steps') != 233):
                raise ValueError('Gemma v6e16 production placement/tracking mismatch')
            return dict(common, kind='grpo', root=tracking['root'], tpu_name=identity['tpu_name'],
                        job_id=tracking['job_id'], config_name='rl_gsm8k_gemma4_26b_a4b_base_start.yml',
                        total_steps=233, created_at=run['created_at'])
'''
assert anchor in s;s=s.replace(anchor,insert+anchor,1)
s=s.replace("'gemma4_sft', 'qwen35_gsm8k', 'grpo', 'chartqa', 'cot_sft', 'cot_sft_central'", "'gemma4_sft', 'qwen35_gsm8k', 'gemma_minishards', 'grpo', 'chartqa', 'cot_sft', 'cot_sft_central'")
anchor="            elif q['kind'] in {'grpo','cot_sft_central'} and boot_time is not None:"
insert='''            elif q['kind'] == 'gemma_minishards' and boot_time is not None:
                started=boot_time + int(before[19]) / os.sysconf('SC_CLK_TCK')
                exact_launch=(q['created_at']-1 <= started <= time.time() and env.get('TPU_NAME') == q['tpu_name'])
                if exact_launch and str(root/'evaluate.py') in args:kind='evaluator'
                elif exact_launch and any(args[i:i+2] == ['--run-id',q['run_id']] for i in range(len(args)-1)):kind='preparing'
'''
assert anchor in s;s=s.replace(anchor,insert+anchor,1)
s=s.replace("('maxtext.trainers.post_train.rl.train_rl' in args or (q['kind']=='cot_sft_central'", "('maxtext.trainers.post_train.rl.train_rl' in args or (q['kind']=='grpo' and str(root/'gemma_production_entry_20260919.py') in args) or (q['kind']=='cot_sft_central'")
anchor="    elif q['kind'] == 'qwen35_gsm8k':\n        log, _ = read"
insert='''    elif q['kind'] == 'gemma_minishards':
        log, log_time=read(('eval.log',),131072,True)
        marker, marker_time=record(('progress.json',));tracked, _=record(('worker.status.json',))
        valid=(tracked.get('run_id')==q['run_id'] and tracked.get('job_id')==q['job_id']
               and type(marker.get('completed')) is int and type(marker.get('total')) is int
               and 0 <= marker['completed'] <= marker['total'] and marker['total'] in {1319,1819}
               and type(marker.get('updated_at')) in (int,float)
               and q['created_at'] <= marker['updated_at'] <= time.time())
        if valid:
            progress=dict(completed=marker['completed'],total=marker['total']);progress_time=marker['updated_at']
            phase=str(marker.get('phase','unknown')).lower()
            counts=re.findall(r'EVAL_PROGRESS dataset=\\w+ completed=([0-9]+)',log)
            if counts and int(counts[-1])>progress['completed']:
                progress['completed']=int(counts[-1]);progress_time=log_time
            if tracked.get('wandb'):wandb=tracked['wandb']
            if tracked.get('exit_code') not in (None,0) and not processes:failure='Evaluation worker exited '+str(tracked['exit_code'])
'''
assert anchor in s;s=s.replace(anchor,insert+anchor,1)
s=s.replace("request['kind'] in {'heldout', 'qwen35_gsm8k'}", "request['kind'] in {'heldout', 'qwen35_gsm8k', 'gemma_minishards'}")
compile(s,str(p),'exec');p.write_text(s)
print('Scoped board adapters registered')
