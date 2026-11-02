import hashlib,json
from pathlib import Path

import pytest

import rlvr_controller_launcher as launcher


def fixtures(tmp_path):
    source=tmp_path/'source.tar.gz';source.write_bytes(b'source')
    config=tmp_path/'config.json';config.write_text(json.dumps(dict(version=1,zone='us-east5-b',accelerator='v6e-32',
        worker_count=8,learning_rate=1e-6,beta=0.04,checkpoint_every=25,prompt_cap=2048,
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),source_subdir='AfterPretraining',
        bootstrap_root_scheme='source-sha256-worker-v1',
        bootstrap_python='/home/rebecca/.local/bin/python3.12',hf_token_file='/home/rebecca/.cache/huggingface/token',
        checkpoint_dir='gs://rebecca_east5/afterpretraining/rlvr/run',coordinator_port=23456,
        final_repo='dureduck/Olmo-3-7B-PostTraining9.8K-RLVR-GRPO')))
    own=tmp_path/'launcher.py';own.write_text('x')
    artifact_sha={'source':hashlib.sha256(source.read_bytes()).hexdigest(),
                  'config':hashlib.sha256(config.read_bytes()).hexdigest(),
                  'controller_launcher':hashlib.sha256(own.read_bytes()).hexdigest()}
    deployment=dict(contract=launcher.CONTRACT,**{name:dict(path=str(path),sha256=artifact_sha[name])
        for name,path in [('source',source),('config',config),('controller_launcher',own)]})
    payload=dict(zone='us-east5-b',accelerator='v6e-32',deployment=deployment)
    receipt=tmp_path/'receipt.json';receipt.write_text(json.dumps(dict(status='COMPLETE',contract=launcher.CONTRACT,
        plan_sha256=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        artifact_sha256=artifact_sha)))
    receipt_spec=dict(path=str(receipt),sha256=hashlib.sha256(receipt.read_bytes()).hexdigest())
    plan=tmp_path/'plan.json';plan.write_text(json.dumps(dict(**payload,
        production_validation=dict(status='COMPLETE',receipt=receipt_spec))))
    context=tmp_path/'context.json';context.write_text(json.dumps(dict(contract=launcher.CONTRACT,deadline=10**20,
        resource=dict(project='vision-mix',zone='us-east5-b',accelerator='v6e-32',tpu_name='tpu'),
        run=dict(run_id='a'*32),plan_sha256=hashlib.sha256(plan.read_bytes()).hexdigest(),
        artifacts=dict(source=str(source),config=str(config),controller_launcher=str(own)))))
    return context


def test_context_binds_exact_east5_recipe_and_source(tmp_path):
    context=fixtures(tmp_path);value,config=launcher.valid_context(context)
    assert value['resource']['tpu_name']=='tpu' and config['prompt_cap']==2048
    source=Path(value['artifacts']['source']);source.write_bytes(b'changed')
    with pytest.raises(RuntimeError,match='source archive changed'):launcher.valid_context(context)


def test_context_rejects_plan_or_receipt_artifact_hash_mismatch(tmp_path):
    context=fixtures(tmp_path);value=json.loads(context.read_text())
    plan=context.with_name('plan.json');plan_value=json.loads(plan.read_text())
    plan_value['deployment']['config']['sha256']='0'*64
    plan.write_text(json.dumps(plan_value));value['plan_sha256']=hashlib.sha256(plan.read_bytes()).hexdigest()
    context.write_text(json.dumps(value))
    with pytest.raises(RuntimeError,match='plan deployment'):launcher.valid_context(context)

    second=tmp_path/'second';second.mkdir()
    context=fixtures(second);value=json.loads(context.read_text())
    plan=context.with_name('plan.json');plan_value=json.loads(plan.read_text())
    receipt=Path(plan_value['production_validation']['receipt']['path'])
    receipt_value=json.loads(receipt.read_text());receipt_value['artifact_sha256']['config']='0'*64
    receipt.write_text(json.dumps(receipt_value))
    plan_value['production_validation']['receipt']['sha256']=hashlib.sha256(receipt.read_bytes()).hexdigest()
    plan.write_text(json.dumps(plan_value));value['plan_sha256']=hashlib.sha256(plan.read_bytes()).hexdigest()
    context.write_text(json.dumps(value))
    with pytest.raises(RuntimeError,match='receipt does not bind'):launcher.valid_context(context)


def test_bootstrap_root_is_source_bound_and_reused_across_run_claims(tmp_path,monkeypatch):
    context_path=fixtures(tmp_path);context,config=launcher.valid_context(context_path)
    first=launcher.bootstrap_root(config,3)
    context['run']['run_id']='b'*32
    second=launcher.bootstrap_root(config,3)
    assert first==second
    assert first==f'/home/rebecca/posttraining8k-rlvr-bootstrap-{config["source_sha256"]}-3'
    assert 'a'*32 not in first and 'b'*32 not in first


def test_prepare_always_invokes_bootstrap_on_exact_source_bound_root(tmp_path,monkeypatch):
    context_path=fixtures(tmp_path);context,config=launcher.valid_context(context_path)
    calls=[]
    monkeypatch.setattr(launcher,'gcloud',lambda *args,**kwargs:calls.append(('gcloud',args)) or '')
    def ssh(resource,index,command,timeout):
        calls.append(('ssh',index,command))
        if 'bootstrap_full_mixture.sh' in command:
            return json.dumps({'status':'ASSETS_AND_CPU_CONTRACTS_READY','production_validated':False})+'\n'
        return ''
    monkeypatch.setattr(launcher,'ssh',ssh)
    assert launcher.prepare_worker(context,config,5)==5
    root=launcher.bootstrap_root(config,5)
    bootstrap=[call for call in calls if call[0]=='ssh' and 'bootstrap_full_mixture.sh' in call[2]]
    assert len(bootstrap)==1 and f'--root {root}' in bootstrap[0][2]
    assert context['run']['run_id'] not in root


def test_prepare_and_launch_are_bounded_to_all_eight_workers(tmp_path,monkeypatch):
    context=fixtures(tmp_path);calls=[]
    monkeypatch.setattr(launcher,'prepare_worker',lambda c,k,i:calls.append(('prepare',i)) or i)
    launcher.run('prepare',context)
    assert calls==[('prepare',i) for i in range(8)]
    calls.clear();monkeypatch.setattr(launcher,'coordinator_ip',lambda *a:'10.0.0.1')
    monkeypatch.setattr(launcher,'launch_worker',lambda c,k,i,coordinator:calls.append((i,coordinator)) or i)
    launcher.run('launch',context)
    assert sorted(calls)==[(i,'10.0.0.1:23456') for i in range(8)]


def test_gcloud_transport_contains_no_lifecycle_mutation(monkeypatch):
    calls=[]
    class Result:returncode=0;stdout='';stderr=''
    monkeypatch.setattr(launcher.subprocess,'run',lambda command,**kw:calls.append(command) or Result())
    launcher.gcloud(dict(tpu_name='x',zone='us-east5-b',accelerator='v6e-32'),0,'ssh','--command=true',timeout=5)
    flat=' '.join(calls[0])
    assert ' tpu-vm ssh ' in ' '+flat+' ' and not any(word in calls[0] for word in ('delete','stop','start','create'))


def test_resume_context_binds_checkpoint_to_lost_producer_attempt(tmp_path):
    context=fixtures(tmp_path);value=json.loads(context.read_text());producer='b'*32
    base='gs://rebecca_east5/afterpretraining/rlvr/run/attempts/'+producer
    value['resume']=dict(mode='resume',start_step=50,checkpoint_path=base+'/run-50',
        marker_uri=base+'/jobman-checkpoint-receipts/run-50.json',marker_generation=7,
        marker_sha256='c'*64,producer_run_id=producer,previous_run_id=producer,
        allowed_producer_run_ids=[producer],last_trustworthy_progress=57)
    context.write_text(json.dumps(value))
    launcher.valid_context(context)
    value['resume']['checkpoint_path']='gs://rebecca_east5/afterpretraining/rlvr/run/run-50'
    context.write_text(json.dumps(value))
    with pytest.raises(RuntimeError,match='resume identity'):
        launcher.valid_context(context)


def test_each_claim_writes_checkpoints_to_its_own_attempt_prefix(tmp_path,monkeypatch):
    context_path=fixtures(tmp_path);context,config=launcher.valid_context(context_path)
    commands=[]
    monkeypatch.setattr(launcher,'gcloud',lambda *a,**k:commands.append(('copy',a)) or '')
    monkeypatch.setattr(launcher,'ssh',lambda resource,index,command,timeout:commands.append(('ssh',command)) or '')
    assert launcher.launch_worker(context,config,3,'10.0.0.1:23456')==3
    launched=next(command for kind,command in commands if kind=='ssh')
    assert 'sudo -n systemd-run --uid=rebecca' in launched
    assert '--property=LimitNOFILE=1048576' in launched
    assert '--property=LimitMEMLOCK=infinity' in launched
    assert 'systemd-run --user' not in launched
    expected=config['checkpoint_dir']+'/attempts/'+context['run']['run_id']
    assert 'RLVR_CHECKPOINT_DIR='+expected in launched
