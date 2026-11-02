import json,pathlib,collections
root=pathlib.Path('/home/rebecca/queue-recovery-20260914'); results=[]
for name in ['results.jsonl','terminal-results.jsonl']:
 p=root/name
 if p.exists():results += [json.loads(x) for x in p.read_text().splitlines()]
lines=['# Queue recovery — 2026-09-14','', 'Scope: current provisioning/error capacity slots; historical absent queues and completed/cancelled workloads excluded. No training launch, checkpoint transfer, or topology change was performed.','', '## Results','', '| Slot | Result | TPU / blocker |','|---|---|---|']
for r in results:
 error=r.get('error','')
 if 'QueuedResourcePerProjectPerZone' in error or 'count quota' in error:detail='Queued-resource count quota exhausted'
 elif 'TPUV5PPreemptible' in error:detail='v5p preemptible quota exhausted (1536 in us-east5-a)'
 elif 'TPUV6EPreemptible' in error:detail='v6e preemptible quota exhausted (64 in europe-west4 / europe-west4-a)'
 else:detail=r.get('name',error)
 lines.append(f"| {r['id']} | {r['outcome']} | {detail} |")
lines += ['', 'A duplicate local reference to rebecca-us-east5-b-v6e32-machine-12 was treated as one cloud identity. Quota-blocked entries are recorded here; this recovery helper does not automatically retry them.', '', 'Raw evidence: results.jsonl, terminal-results.jsonl, inspection.json, verification.json.']
(root/'report.md').write_text('\n'.join(lines)+'\n')
print(dict(collections.Counter(r['outcome'] for r in results)))
