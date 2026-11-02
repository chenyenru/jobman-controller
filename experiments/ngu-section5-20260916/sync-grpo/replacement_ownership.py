"""Narrow platform classification for the approved DeepScaleR replacement.

Preserves generic probe uncertainty and device checks. Never ignores training,
unknown containers, package updates, or changed process identities.
"""
import inspect


def platform_process(entry, executable, units):
    import os
    services = {
        '/usr/sbin/multipathd':'multipathd.service',
        '/usr/bin/udevadm':'systemd-udevd.service',
        '/usr/lib/snapd/snapd':'snapd.service',
        '/usr/bin/containerd':'containerd.service',
        '/usr/bin/containerd-shim-runc-v2':'containerd.service',
        '/usr/sbin/chronyd':'chrony.service',
        '/usr/sbin/dhclient':'tpu-worker-configuration.service',
        '/usr/bin/dockerd':'docker.service',
        '/usr/libexec/packagekitd':'packagekit.service',
    }
    if executable in services:
        return units == [services[executable]]
    args = (entry/'cmdline').read_bytes().decode().strip('\0').split('\0')
    if executable == '/usr/bin/python3.10':
        scripts = {'unattended-upgrades.service':'/usr/share/unattended-upgrades/unattended-upgrade-shutdown',
                   'networkd-dispatcher.service':'/usr/bin/networkd-dispatcher'}
        return len(units or []) == 1 and len(args)>1 and args[1] == scripts.get(units[0])
    if executable == '/usr/bin/docker':
        return units in [[x] for x in ('cloud-ssa-agents.service','google-collectd.service',
            'google-runtime-monitor.service','healthagent.service','monitoringagent.service',
            'tpu-runtime.service','vbarcontrolagent.service')]
    if executable == '/usr/bin/dash' and units == ['cloud-ssa-agents.service']:
        return len(args)==2 and args[1]=='/var/scripts/bootstrap-agent.sh'
    cgroup = (entry/'cgroup').read_text()
    matches = [c for c in PLATFORM_CONTAINERS if c['Id'] in cgroup]
    if len(matches)!=1 or units:
        return False
    container = matches[0]
    allowed = {'/tpu-runtime':{'/fake_tensorflow/main'},
        '/instance_agent':{'/agents/bin/service_agent'},
        '/vbarcontrolagent':{'/vbar_control_agent_files/bin/vbar_control_agent'},
        '/healthagent':{'/tpu_agents/bin/healthAgent'},
        '/monitoringagent':{'/monitoring_agent/bin/monitoringAgent'},
        '/google-runtime-monitor':{'/runtime_monitor_files/bin/runtime_monitor'},
        '/google-collectd':{'/opt/collectd/sbin/collectd'}}
    if executable in allowed[container['Name']]:
        return True
    if container['Name']=='/google-collectd':
        return (executable=='/bin/dash' and args==['/bin/sh','-c','bash /collectd/run.sh'] and int(entry.name)==container['State']['Pid']) or (executable=='/bin/bash' and args==['bash','/collectd/run.sh'])
    return False


PINS = {
'/google-runtime-monitor':'b10283db4b2a3971791f516af8b7e4b33d9f49b6933180c6cf656ca52e10333b',
'/monitoringagent':'cc2d5a5dee8026f77083faddd7f203b5153751f96b20bf4231261301bd7b2fe4',
'/healthagent':'f787a93bd86d0ada09fe6fd053b4612d87a30be219c09cfc2283c961c95a04a1',
'/google-collectd':'26bb70d61433a5c3bdc5e2b5472c14eaa132663cc788fced4fc07da29915a21f',
'/vbarcontrolagent':'96c58c5852a2f40e14252669314ebe02961ccb4be383af07756caaa8efcbe213',
'/instance_agent':'0c1928f14563c6a6dcc7474d087d31bc748e4e6e6135f9aadecf740c93d85ab1',
'/tpu-runtime':'bae13a66af55f1ecb769f2e0bfb6100225fdf75c9128105b2c3346a03667b527'}


def source():
    from jobman.board_probe import _worker_source
    original = _worker_source()
    original = original.replace('if v5p_holder_shell(executable, units, ancestors):',
        'if platform_process(entry, executable, units) or v5p_holder_shell(executable, units, ancestors):')
    original = original.replace('elif v5p_holder_plumbing(executable, units, ancestors):',
        'elif platform_process(entry, executable, units) or v5p_holder_plumbing(executable, units, ancestors):')
    header = '''import json,subprocess
ids=subprocess.run(['docker','ps','-q'],capture_output=True,text=True,check=True,timeout=15).stdout.split()
if len(ids)!=7:raise ValueError('Unexpected container inventory')
PLATFORM_CONTAINERS=json.loads(subprocess.run(['docker','inspect',*ids],capture_output=True,text=True,check=True,timeout=15).stdout)
if {c['Name'] for c in PLATFORM_CONTAINERS} != set(PINS):raise ValueError('Unknown platform container')
for c in PLATFORM_CONTAINERS:
 if c['Image']!='sha256:'+PINS[c['Name']] or c['State']['Status']!='running':raise ValueError('Changed platform image/state')
'''
    return 'PINS='+repr(PINS)+'\n'+header+inspect.getsource(platform_process)+'\n'+original
