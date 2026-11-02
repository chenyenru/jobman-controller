from ops import *
from concurrent.futures import ThreadPoolExecutor
claim=json.loads((ROOT/'claim.json').read_text());tag=claim['run_id'][:8]
print(ssh('sudo -n systemctl restart ngu-qwen-coordinator-'+tag))
def go(w):print(w,ssh('sudo -n systemctl restart ngu-qwen-multihost-'+tag+'-w'+str(w),worker=w),flush=True)
with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(go,range(8)))
