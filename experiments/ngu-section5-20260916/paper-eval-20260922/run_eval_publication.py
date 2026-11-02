"""Publish one checkpoint's eval weights through its source-region relay VM.

Usage: run_eval_publication.py <spec.json> <receipt.json>
The HF token travels only over the SSH session's stdin (as run_relay.py does);
it is never written to disk on the relay or printed.
"""
import json, shlex, subprocess, sys
from pathlib import Path
R = Path(__file__).parent
CONFIG = Path('/home/rebecca/controller/central-recovery-20260920/config.json')


def main():
    spec = json.loads(Path(sys.argv[1]).read_text()); relay = json.loads(CONFIG.read_text())['checkpoint_relays'][spec['region']]
    assert relay['zone'].rsplit('-', 1)[0] == spec['region']
    node = json.loads(subprocess.run(['gcloud', 'compute', 'instances', 'describe', relay['instance'], '--project=vision-mix', '--zone=' + relay['zone'],
                                      '--format=json'], capture_output=True, text=True, check=True, timeout=60).stdout)
    assert node['status'] == 'RUNNING'
    ip = node['networkInterfaces'][0]['accessConfigs'][0]['natIP']
    from huggingface_hub import get_token
    token = get_token(); assert token
    code = ("import json,os,subprocess,sys,pathlib;v=json.load(sys.stdin);p=pathlib.Path('/home/rebecca/eval-publisher');p.mkdir(exist_ok=True);"
            "(p/'publish_eval_weights.py').write_text(v['script']);"
            "r=subprocess.run([%r,str(p/'publish_eval_weights.py')],input=json.dumps({'spec':v['spec']}),text=True,env=dict(os.environ,HF_TOKEN=v['token']));"
            "sys.exit(r.returncode)") % relay['python']
    payload = json.dumps(dict(script=(R / 'publish_eval_weights.py').read_text(), spec=spec, token=token))
    p = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=accept-new', '-i', '/home/rebecca/.ssh/google_compute_engine',
                        'rebecca@' + ip, 'python3 -c ' + shlex.quote(code)], input=payload, capture_output=True, text=True, timeout=7200)
    if p.returncode: raise SystemExit('Relay publication failed: ' + p.stderr[-1500:])
    rec = json.loads([x for x in p.stdout.splitlines() if x.startswith('EVAL_WEIGHTS=')][-1].split('=', 1)[1])
    assert rec['step'] == spec['step'] and rec['source'] == spec['source']
    Path(sys.argv[2]).write_text(json.dumps(rec, indent=2))


if __name__ == '__main__':
    main()
