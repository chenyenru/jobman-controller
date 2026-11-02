"""Render a local experiment checklist and per-resource TPU inventory."""
import json,time
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parent.parent
NAMES={
'gemma4-26b-a4b-gsm8k-grpo-base-start-20260912-r1':'GSM8K RL-Zero / GRPO',
'gemma4-26b-a4b-gsm8k-synthetic-cot6144-sft-20260916':'GSM8K synthetic-CoT SFT',
'qwen3-4b-base-deepscaler-sync-grpo-20260917':'Qwen3 4B Base DeepScaleR',
'gemma4-base-grpo-v6e8-memory-diagnostic-20260915':'Gemma v6e-8 memory diagnostic',
'gemma4-base-grpo-v6e32-auto-smoke-20260916':'Gemma v5p-32 parity diagnostic',
'gemma4-base-grpo-v6e32-staged-east5-20260917':'Gemma east5 v6e-32 staging'}
def safe(x):return str(x if x is not None else 'unverified').replace('|','/').replace('\n',' ')
def stamp(x):
 return datetime.fromtimestamp(x,timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC') if isinstance(x,(int,float)) else 'unverified'
def write(snapshot,summary):
 now=time.time();status=json.loads((ROOT/'status.json').read_text());old={e.get('id',e.get('experiment_id')):e for e in status.get('experiments',[])}
 experiments=[]
 for e in snapshot.get('experiments',[]):
  eid=e.get('experiment_id',e.get('id'))
  if eid not in NAMES:continue
  a=e.get('activity') or {};progress=e.get('progress') or {};durable=old.get(eid,{}).get('durable_checkpoint') or {}
  experiments.append({'id':eid,'name':NAMES[eid],'complete':bool(e.get('completed_at')),'activity':a.get('label',a.get('state','unverified')) if isinstance(a,dict) else a,'reason':a.get('reason','') if isinstance(a,dict) else '', 'lifecycle':e.get('lifecycle'),'optimizer_step':progress.get('completed') if progress.get('unit')=='optimizer_steps' else None,'progress_at':progress.get('observed_at'),'durable_step':durable.get('optimizer_step'),'resources':e.get('assigned_resource_ids') or [r['resource_id'] for r in snapshot.get('resources',[]) if (r.get('reservation') or {}).get('experiment_id')==eid]})
 resources=[]
 for r in snapshot.get('resources',[]):
  if not str(r.get('accelerator','')).startswith(('v6e-','v5p-')):continue
  a=r.get('workload_activity') or {};reservation=r.get('reservation') or {}
  resources.append({'resource_id':r['resource_id'],'tpu_name':r.get('tpu_name'),'accelerator':r.get('accelerator'),'zone':r.get('zone'),'cloud':r.get('cloud_state'),'cloud_at':r.get('cloud_observed_at'),'owner':reservation.get('experiment_id') or reservation.get('job_id') or reservation.get('kind'),'activity':a.get('label',a.get('state','unverified')),'activity_at':a.get('observed_at'),'idle_verified':r.get('verified_idle') is True})
 from live_inventory import refresh
 inventory=refresh()
 board_by_name={r['tpu_name']:r for r in resources}
 current=[];requests=[]
 for zone in inventory.get('zones',[]):
  for node in zone['nodes']:
   if not str(node.get('type','')).startswith(('v6e-','v5p-')):continue
   board=board_by_name.get(node['name'],{})
   current.append(dict(node,zone=zone['zone'],cloud_at=zone['at'],inventory_complete=zone['complete'],resource_id=board.get('resource_id'),owner=board.get('owner'),activity=board.get('activity','unverified'),activity_at=board.get('activity_at')))
  for request in zone['requests']:
   if not any(str(n.get('type','')).startswith(('v6e-','v5p-')) for n in request['nodes']):continue
   requests.append(dict(request,zone=zone['zone'],observed_at=zone['at'],inventory_complete=zone['complete']))
 (ROOT/'historical-controller-slots.json').write_text(json.dumps({'updated_at':now,'note':'Controller records, NOT current Cloud requests','resources':resources},indent=2)+'\n')
 document={'updated_at':now,'board_generated_at':snapshot.get('generated_at'),'experiments':experiments,'resources':current,'requests':requests,'inventory':inventory,'source':'Live Cloud TPU requests and nodes; board used only to attach matching workload evidence','management_status':str(ROOT/'status.json')}
 lines=['# Experiment and TPU checklist','',f'Updated: {stamp(now)}. Refreshes with the existing monitor.','', 'Unchecked means unfinished; assigned capacity does not imply training. Times identify source evidence, not progress since this refresh.','', '| Experiment | Complete | Current activity | Optimizer step / measured at | Durable step | Assigned resources |','|---|---|---|---|---|---|']
 for e in experiments:lines.append('| '+' | '.join(map(safe,[e['name'],'yes' if e['complete'] else 'no',e['activity'],f"{e['optimizer_step']} / {stamp(e['progress_at'])}" if e['optimizer_step'] is not None else 'unverified',e['durable_step'],', '.join(e['resources']) or 'none']))+' |')
 lines+=['','## Experiment completion checklist','']
 for e in experiments:lines.append(f"- [{'x' if e['complete'] else ' '}] {e['name']}: {safe(e['reason'])}")
 notes=ROOT/'checklist-next-actions.md'
 if notes.exists():lines+=['',notes.read_text().strip()]
 lines+=['','## Current Cloud TPU requests','',f"{len(requests)} current Rebecca v6e/v5p queued resources found in the configured zones. Cloud read: {stamp(inventory.get('attempted_at'))}. Pending requests and allocated nodes are separate counts. Historical controller slots are excluded.",'']
 for zone in inventory.get('zones',[]):
  if not zone['complete']:lines.append(f"Inventory incomplete for {zone['zone']}: {safe(zone.get('error'))}; retained evidence time {stamp(zone.get('at'))}.")
 lines+=['','| Current request | Zone / type | Request state | Current node state |','|---|---|---|---|']
 node_by_name={n['name']:n for n in current}
 for q in requests:
  node_states=', '.join(n['name']+': '+node_by_name[n['name']]['state'] for n in q['nodes'] if n['name'] in node_by_name) or 'No allocated node returned'
  lines.append('| '+' | '.join(map(safe,[q['name'],q['zone']+' / '+', '.join(n.get('type','unknown') for n in q['nodes']),q['state'],node_states]))+' |')
 lines+=['','## Current allocated nodes and utilization','',f"{len(current)} v6e/v5p nodes returned by Cloud. READY is hardware state, not verified useful activity.",'','| Physical TPU / node ID | Type / zone | Cloud state | Reservation | Worker activity / evidence time |','|---|---|---|---|---|']
 for n in current:lines.append('| '+' | '.join(map(safe,[n['name']+' / '+str(n.get('id')),n['type']+' / '+n['zone'],n['state'],n['owner'],str(n['activity'])+' / '+stamp(n['activity_at'])]))+' |')
 lines+=['','Historical controller slots are retained separately in [historical-controller-slots.json]('+str(ROOT/'historical-controller-slots.json')+'); they are not current requests.']
 for name,raw in [('checklist.json',json.dumps(document,indent=2)+'\n'),('CHECKLIST.md','\n'.join(lines)+'\n')]:
  path=ROOT/name;tmp=path.with_suffix('.tmp');tmp.write_text(raw);tmp.replace(path)
