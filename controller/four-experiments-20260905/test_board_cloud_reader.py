import json
import sqlite3
from datetime import datetime, timezone
from urllib.error import HTTPError

import pytest

from board_cloud_reader import API_TIMEOUT, ExactTpuReader, _NoRedirect, _request_json

ACCOUNT = 'test-service@project.iam.gserviceaccount.com'
NOW = 1788831000
IDENTITY = dict(project='test-project', zone='us-east5-b', tpu_name='test-tpu', accelerator='v6e-8')
NODE = dict(name='projects/test-project/locations/us-east5-b/nodes/test-tpu', acceleratorType='v6e-8',
            state='READY', id='12345', createTime='2026-09-08T00:00:00Z', networkEndpoints=[{'ipAddress': '192.0.2.1'}])


@pytest.fixture
def config(tmp_path, monkeypatch):
    for key in ('CLOUDSDK_ACTIVE_CONFIG_NAME','CLOUDSDK_CORE_ACCOUNT','CLOUDSDK_AUTH_IMPERSONATE_SERVICE_ACCOUNT',
                'CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE','CLOUDSDK_AUTH_ACCESS_TOKEN_FILE','CLOUDSDK_AUTH_ACCESS_TOKEN'):
        monkeypatch.delenv(key, raising=False)
    (tmp_path/'configurations').mkdir()
    (tmp_path/'active_config').write_text('default')
    (tmp_path/'configurations/config_default').write_text('[core]\naccount='+ACCOUNT+'\n')
    with sqlite3.connect(tmp_path/'credentials.db') as con:
        con.execute('CREATE TABLE credentials (account_id TEXT, value TEXT)')
        con.execute('INSERT INTO credentials VALUES (?,?)',(ACCOUNT,json.dumps(dict(type='gce',service_account_email=ACCOUNT))))
    with sqlite3.connect(tmp_path/'access_tokens.db') as con:
        con.execute('CREATE TABLE access_tokens (account_id TEXT, access_token TEXT, token_expiry TEXT)')
        con.execute('INSERT INTO access_tokens VALUES (?,?,?)',(ACCOUNT,'existing-token',datetime.fromtimestamp(NOW+300,timezone.utc).isoformat()))
    return tmp_path


def test_cached_token_exact_read_no_auth_mutation(config):
    before={name:(config/name).read_bytes() for name in ('credentials.db','access_tokens.db')}
    calls=[]
    def request(req,timeout,**kw):
        calls.append((req,timeout,kw)); return NODE
    reader=ExactTpuReader(gcloud_root=config,request_json=request,clock=lambda:NOW)
    assert reader.describe(IDENTITY)==NODE
    assert reader.describe(IDENTITY)==NODE
    assert len(calls)==2
    for req,timeout,kw in calls:
        assert req.full_url=='https://tpu.googleapis.com/v2/projects/test-project/locations/us-east5-b/nodes/test-tpu'
        assert req.get_method()=='GET' and req.data is None
        assert req.get_header('Authorization')=='Bearer existing-token'
        assert timeout==API_TIMEOUT and kw=={}
    assert before=={name:(config/name).read_bytes() for name in before}


def test_expired_gce_token_refreshes_only_configured_attached_account(config):
    calls=[]
    def request(req,timeout,**kw):
        calls.append((req,timeout,kw))
        if kw.get('metadata'):
            assert ACCOUNT.replace('@','%40') in req.full_url
            assert req.get_header('Metadata-flavor')=='Google'
            assert req.get_header('Authorization') is None
            return dict(access_token='new-in-memory-token',expires_in=3600,token_type='Bearer')
        assert req.get_header('Authorization')=='Bearer new-in-memory-token'
        return NODE
    reader=ExactTpuReader(gcloud_root=config,request_json=request,clock=lambda:NOW+400)
    assert reader.describe(IDENTITY)==NODE
    assert reader.describe(IDENTITY)==NODE
    assert len(calls)==3
    with sqlite3.connect(config/'access_tokens.db') as con:
        assert con.execute('SELECT access_token FROM access_tokens').fetchone()[0]=='existing-token'


def test_metadata_never_substitutes_different_account(config):
    with sqlite3.connect(config/'credentials.db') as con:
        con.execute('UPDATE credentials SET value=?',(json.dumps(dict(type='gce',service_account_email='different@example.com')),))
    reader=ExactTpuReader(gcloud_root=config,request_json=lambda *a,**k:pytest.fail('network'),clock=lambda:NOW+400)
    with pytest.raises(ValueError,match='matching attached-service-account'):
        reader.describe(IDENTITY)


def test_impersonated_credentials_fail_closed(config):
    (config/'configurations/config_default').write_text('[core]\naccount='+ACCOUNT+'\n[auth]\nimpersonate_service_account=another@example.com\n')
    reader=ExactTpuReader(gcloud_root=config,request_json=lambda *a,**k:pytest.fail('network'),clock=lambda:NOW)
    with pytest.raises(ValueError,match='cannot substitute'):
        reader.describe(IDENTITY)


@pytest.mark.parametrize('change',[{'project':'other-project'},{'zone':'us-east1-b'},{'tpu_name':'other-tpu'},{'accelerator':'v6e-32'}])
def test_exact_rest_response_identity_mismatch_rejected(config,change):
    reader=ExactTpuReader(gcloud_root=config,request_json=lambda *a,**k:NODE,clock=lambda:NOW)
    with pytest.raises(ValueError,match='identity does not match'):
        reader.describe(dict(IDENTITY,**change))


def test_resource_path_injection_cannot_redirect_credentials(config):
    reader=ExactTpuReader(gcloud_root=config,request_json=lambda *a,**k:pytest.fail('network'),clock=lambda:NOW)
    with pytest.raises(ValueError,match='invalid exact resource'):
        reader.describe(dict(IDENTITY,tpu_name='../other'))
    assert _NoRedirect().redirect_request(None,None,302,'',{},'https://elsewhere.example') is None


@pytest.mark.parametrize('code,meaning',[(403,'permission denied'),(404,'exact resource not found')])
def test_http_failures_show_status_without_response_body(monkeypatch,code,meaning):
    from types import SimpleNamespace
    from urllib.request import Request
    def fail(*a,**k):
        raise HTTPError('https://tpu.googleapis.com',code,'secret diagnostic',{},None)
    monkeypatch.setattr('board_cloud_reader.build_opener',lambda *a:SimpleNamespace(open=fail))
    with pytest.raises(ValueError,match=f'HTTP {code}: {meaning}') as exc:
        _request_json(Request('https://tpu.googleapis.com'),10)
    assert 'secret' not in str(exc.value)


def test_transient_identity_lookup_is_retried_then_succeeds(monkeypatch):
    from types import SimpleNamespace
    from urllib.request import Request
    import board_cloud_reader as m
    calls=[]; delays=[]
    class Resp:
        def __enter__(self):return self
        def __exit__(self,*a):return False
        def read(self,n):return b'{"ok": true}'
    def open_(request,timeout):
        calls.append(timeout)
        if len(calls)<3:raise TimeoutError('timed out')
        return Resp()
    monkeypatch.setattr('board_cloud_reader.build_opener',lambda *a:SimpleNamespace(open=open_))
    monkeypatch.setattr('board_cloud_reader._sleep',delays.append)
    assert m._request_json(Request('https://tpu.googleapis.com'),10)=={'ok':True}
    assert calls==[10,10,10] and delays==list(m.RETRY_DELAYS)


def test_transient_identity_lookup_gives_up_after_retries(monkeypatch):
    from types import SimpleNamespace
    from urllib.request import Request
    import board_cloud_reader as m
    monkeypatch.setattr('board_cloud_reader.build_opener',lambda *a:SimpleNamespace(open=lambda request,timeout:(_ for _ in ()).throw(TimeoutError())))
    monkeypatch.setattr('board_cloud_reader._sleep',lambda s:None)
    with pytest.raises(ValueError,match='timed out after 10 seconds'):
        m._request_json(Request('https://tpu.googleapis.com'),10)


def test_http_errors_are_not_retried(monkeypatch):
    from types import SimpleNamespace
    from urllib.request import Request
    import board_cloud_reader as m
    n=[]
    def fail(request,timeout):
        n.append(1);raise HTTPError('https://tpu.googleapis.com',403,'forbidden',{},None)
    monkeypatch.setattr('board_cloud_reader.build_opener',lambda *a:SimpleNamespace(open=fail))
    monkeypatch.setattr('board_cloud_reader._sleep',lambda s:pytest.fail('slept'))
    with pytest.raises(ValueError,match='permission denied'):
        m._request_json(Request('https://tpu.googleapis.com'),10)
    assert n==[1]
