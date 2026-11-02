"""Release unused duplicate registrations backed by the capacity recovery journal."""
import json,time,sys,yaml
from pathlib import Path
from jobman.database import Database
from jobman.board import BoardRegistry,default_registry_path
from jobman.board_assignments import request_lock
Q=Path('/home/rebecca/queue-recovery-20260914');P=Path(__file__).parent
def main(apply=False):
 db=Database();report=[]
 with request_lock(db.root):
  journal=json.loads((Q/'recover-all-ongoing-journal.json').read_text());names={}
  for rid,entry in journal.items():
   x=entry.get('replacement',{})
   for name in [x.get('old'),x.get('new'),*x.get('failed_names',[])]:
    if name:names[name]=rid
  registry_path=default_registry_path(db);registry=yaml.safe_load(registry_path.read_text())
  with db.connect() as con:rows=[dict(r) for r in con.execute("SELECT * FROM resources WHERE queue_name LIKE 'rebecca-discovered-%' OR queue_name LIKE 'eval-existing-%'")]
  for r in rows:
   rid=r['id'];owner=names.get(r['tpu_name'])
   if not owner:continue
   with db.connect() as con:
    history=any(con.execute(f'SELECT 1 FROM {t} WHERE {col}=? LIMIT 1',(rid,)).fetchone() for t,col in [('external_runs','resource_id'),('jobs','current_resource'),('attempts','resource_id'),('capacity_requests','resource_id')])
   if history:report.append({'resource':rid,'action':'preserved-workload-history'});continue
   item={'resource':rid,'tpu':r['tpu_name'],'canonical_owner':owner,'action':'release-unused-alias' if apply else 'would-release'}
   report.append(item)
   if apply:
    for e in registry['experiments']:
     if rid in e.get('assigned_resource_ids',[]):e['assigned_resource_ids'].remove(rid)
    BoardRegistry.model_validate(registry)
    tmp=registry_path.with_suffix('.coordination.tmp');tmp.write_text(yaml.safe_dump(registry,sort_keys=False));tmp.replace(registry_path)
    db.release_unused_discovery_registration(rid,r['tpu_name'])
 (P/'discovery-reconciliation.json').write_text(json.dumps({'at':time.time(),'apply':apply,'records':report},indent=2))
 print(json.dumps(report,indent=2))
if __name__=='__main__':main('--apply' in sys.argv)
