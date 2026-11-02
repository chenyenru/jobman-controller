from ops import *
from concurrent.futures import ThreadPoolExecutor
state=json.loads((ROOT/'monitor-state.json').read_text());assert state['failures']==2 and state['last_progress_step']==25

def collect(w):
 code="import pathlib,json,subprocess;r=pathlib.Path("+repr(str(ROOT))+");print(json.dumps({'batch':json.loads((r/'step-00025/batch.json').read_text()),'devices':subprocess.run(['sudo','-n','fuser','/dev/vfio/0','/dev/vfio/1','/dev/vfio/2','/dev/vfio/3'],capture_output=True,text=True).stdout}))"
 data=json.loads(ssh('python3 -c '+shlex.quote(code),worker=w))
 assert not data['devices'].strip(),f'Worker {w} devices active'
 return data['batch']
with ThreadPoolExecutor(max_workers=8) as pool:batches=list(pool.map(collect,range(8)))
p=json.loads((ROOT/'protocol.json').read_text())
assert all(b['protocol_hash']==p['protocol_hash'] and b['denominator']==batches[0]['denominator'] and b['next_cursor']==batches[0]['next_cursor'] for b in batches)
assert batches[0]['denominator']==sum(len(c['tokens']) for b in batches for c in b['group']['completions'])
payload=json.dumps(dict(step=25,start_cursor=272,batches=batches)).encode();target=ROOT/'step-00025/accepted-batch.json';target.parent.mkdir(exist_ok=True);target.write_bytes(payload);put(target,payload)
print('Preserved all eight accepted groups; response tokens',batches[0]['denominator'],flush=True)
def stop(w):
 unit='ngu-qwen-multihost-dfcb7853-r1-w'+str(w)+'.service'
 ssh('if [ "$(systemctl show -p LoadState --value '+unit+')" != not-found ]; then sudo -n systemctl stop '+unit+'; fi',worker=w)
with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(stop,range(8)))
ssh('if [ "$(systemctl show -p LoadState --value ngu-qwen-coordinator-dfcb7853-r1.service)" != not-found ]; then sudo -n systemctl stop ngu-qwen-coordinator-dfcb7853-r1.service; fi')
state.update(launch_attempt=2,phase='TARGETED_SHARDING_FIX',targeted_fix='Global input rows sliced by actual mesh; reuse accepted step25 rollout')
(ROOT/'monitor-state.json').write_text(json.dumps(state,indent=2))
subprocess.run([sys.executable,str(ROOT/'launch.py'),'2'],check=True)
