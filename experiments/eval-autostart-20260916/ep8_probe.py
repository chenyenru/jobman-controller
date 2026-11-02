"""Classify the observed stock v6e-8 image services, retaining process/device checks."""
import json,shlex
from jobman.board_probe import _worker_source

def verify(i,ssh):
 assert i['accelerator']=='v6e-8' and i['zone']=='europe-west4-a'
 source=_worker_source().replace('v5p-multihost-holder','v6e8-evaluation-image')
 # Observed kernel executable and exact systemd unit of DHCP on this image.
 source=source.replace("'/usr/sbin/multipathd': {'multipathd.service'},", "'/usr/sbin/multipathd': {'multipathd.service'},\n            '/usr/sbin/dhclient': {'tpu-worker-configuration.service'},")
 source=source.replace("'cloud-ssa-agents.service', 'google-collectd.service',", "'cloud-ssa-agents.service', 'google-collectd.service', 'google-fluentd.service',")
 source=source.replace("[['networkd-dispatcher.service'], ['unattended-upgrades.service']]", "[['networkd-dispatcher.service'], ['unattended-upgrades.service'], ['apt-daily.service']]")
 source=source.replace("units == ['cloud-ssa-agents.service'])", "units in [['cloud-ssa-agents.service'], ['apt-daily.service']])")
 request={'index':0,'family':'vfio','devices_expected':8,'platform_profile':'v6e8-evaluation-image','capacity_script_sha256':[]}
 out=ssh(i,'sudo -n python3 -c '+shlex.quote(source)+' '+shlex.quote(json.dumps(request)))
 x=json.loads(out.strip().splitlines()[-1])
 assert x.get('device_idle') is True and not x.get('error') and not x.get('device_pids'),x
 return x
