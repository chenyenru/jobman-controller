import pytest

import deploy_europe_geo3k_source as deploy


@pytest.mark.parametrize('state',['CREATING','STOPPED','PREEMPTED','UNKNOWN',''])
def test_source_transfer_is_not_attempted_until_ready(monkeypatch,capsys,state):
    calls=[]
    monkeypatch.setattr(deploy.subprocess,'check_output',lambda *a,**k:state+'\n')
    monkeypatch.setattr(deploy.subprocess,'run',lambda *a,**k:calls.append(a))
    deploy.main()
    assert not calls
    assert 'DEPLOYMENT_DEFERRED' in capsys.readouterr().out
