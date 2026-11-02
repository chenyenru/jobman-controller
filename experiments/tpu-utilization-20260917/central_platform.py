"""Central v6e-32 platform pins verified on all eight workers; unknown owners fail closed."""
import sys
sys.path.insert(0,'/home/rebecca/ngu-section5-20260916/sync-grpo')
import replacement_ownership as base


def replaced_system_service(executable, units, args):
 """Exact post-upgrade service identities verified on SFT worker3; no workload exemption."""
 allowed = {
  ('/usr/bin/google_osconfig_agent (deleted)', 'google-osconfig-agent.service'): ['/usr/bin/google_osconfig_agent'],
  ('/usr/bin/python3.10 (deleted)', 'unattended-upgrades.service'): ['/usr/bin/python3','/usr/share/unattended-upgrades/unattended-upgrade-shutdown','--wait-for-signal'],
  ('/usr/bin/python3.10 (deleted)', 'networkd-dispatcher.service'): ['/usr/bin/python3','/usr/bin/networkd-dispatcher','--run-startup-triggers'],
  ('/usr/sbin/agetty (deleted)', 'serial-getty@ttyS0.service'): ['/sbin/agetty','-o','-p -- '+chr(92)+'u','--keep-baud','115200,57600,38400,9600','ttyS0','vt220'],
  ('/usr/sbin/agetty (deleted)', 'getty@tty1.service'): ['/sbin/agetty','-o','-p -- '+chr(92)+'u','--noclear','tty1','linux'],
 }
 return len(units or []) == 1 and allowed.get((executable, units[0])) == args

def verified_apt_process(entry, executable, units):
 if units != ["apt-daily-upgrade.service"] or entry.stat().st_uid != 0:return False
 args = tuple((entry/"cmdline").read_bytes().decode().strip(chr(0)).split(chr(0)))
 return (executable, args) in {('/usr/bin/python3.10', ('/usr/bin/python3', '/usr/lib/update-notifier/apt-check', '--human-readable')), ('/usr/bin/python3.10 (deleted)', ('/usr/bin/python3', '/usr/bin/unattended-upgrade')), ('/usr/bin/dash', ('/bin/sh', '/usr/lib/apt/apt.systemd.daily', 'lock_is_held', 'install')), ('/usr/bin/dash', ('/bin/sh', '/usr/lib/apt/apt.systemd.daily', 'install')), ('/usr/bin/dash', ('/bin/sh', '-e', '/usr/lib/update-notifier/update-motd-updates-available')), ('/usr/bin/dash', ('sh', '-c', 'if [ -d /var/lib/update-notifier ]; then touch /var/lib/update-notifier/dpkg-run-stamp; fi; /usr/lib/update-notifier/update-motd-updates-available 2>/dev/null || true'))}


def source():
 import inspect
 s=base.source()
 s=s.replace('    import os\n', "    import os\n    if replaced_system_service(executable, units, (entry/'cmdline').read_bytes().decode().strip(chr(0)).split(chr(0))):return True\n", 1)
 s=s.replace('def platform_process(', inspect.getsource(replaced_system_service)+'\ndef platform_process(', 1)
 s=s.replace('def platform_process(', inspect.getsource(verified_apt_process)+'\ndef platform_process(', 1)
 s=s.replace('    import os\n', '    import os\n    if verified_apt_process(entry, executable, units):return True\n', 1)
 pins=dict(base.PINS);pins['/google-fluentd']='5b6be2b88afb8a9b64ad6c6eaf81f2678a69005f1c0de9561bd689b691e6fd61'
 pins['/vbarcontrolagent']='3a3e3fe10c115e242f0279df25ffb50447617b4efbf560981aa143cfcdc4cd4d'
 s='PINS='+repr(pins)+'\n'+s.split('\n',1)[1]
 s=s.replace('len(ids)!=7','len(ids) not in (7,8)')
 s=s.replace("{c['Name'] for c in PLATFORM_CONTAINERS} != set(PINS)", "{c['Name'] for c in PLATFORM_CONTAINERS} not in (set(PINS), set(PINS)-{'/google-fluentd'})")
 s=s.replace("allowed[container['Name']]","allowed.get(container['Name'],set())")
 s=s.replace("'tpu-runtime.service','vbarcontrolagent.service'", "'tpu-runtime.service','vbarcontrolagent.service','google-fluentd.service'")
 s=s.replace("'/usr/lib/snapd/snapd':'snapd.service'", "'/usr/lib/snapd/snapd':'snapd.service', '/snap/snapd/27738/usr/lib/snapd/snapd':'snapd.service'")
 return s
