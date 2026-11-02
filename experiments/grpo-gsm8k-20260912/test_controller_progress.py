"""Progress must be read whether or not provenance capture fails."""
import ast,unittest
from pathlib import Path
ROOT=Path(__file__).parent
BRANCHES=['v5p64-east5-production-20260919','v6e16-step2-resume-20260920','v6e32-east5-recovery-20260919']

class ProgressNotInExcept(unittest.TestCase):
 def test_step_assigned_outside_except(self):
  for d in BRANCHES:
   tree=ast.parse((ROOT/d/'controller.py').read_text())
   for node in ast.walk(tree):
    if isinstance(node,ast.ExceptHandler):
     names={t.id for n in node.body if isinstance(n,ast.Assign) for t in n.targets if isinstance(t,ast.Name)}
     self.assertNotIn('step',names,d)
 def test_rollout_module_bundled(self):
  for d in BRANCHES:
   self.assertIn("'gemma_rollout_audit.py'",(ROOT/d/'controller.py').read_text(),d)
   self.assertTrue((ROOT/d/'gemma_rollout_audit.py').exists(),d)


def helpers(d):
 """Load the pure maintenance helpers from a controller without importing it."""
 import time
 tree=ast.parse((ROOT/d/'controller.py').read_text())
 keep=[n for n in tree.body if (isinstance(n,ast.FunctionDef) and n.name in ('maintenance_since','maintenance_recent')) or (isinstance(n,ast.Assign) and any(getattr(t,'id',None)=='MAINTENANCE_WINDOW' for t in n.targets))]
 ns={'time':time};exec(compile(ast.Module(body=keep,type_ignores=[]),d,'exec'),ns);return ns

class MaintenanceRequeue(unittest.TestCase):
 DESC={'healthDescription':'The TPU had a maintenance event at 2026-09-22T03:41:52.727414568Z'}
 def test_event_after_attempt_start_is_detected(self):
  import datetime
  at=datetime.datetime(2026,9,22,3,41,52,tzinfo=datetime.timezone.utc).timestamp()
  for d in BRANCHES:
   h=helpers(d)
   self.assertEqual(h['maintenance_since'](self.DESC,at-60),at)
   self.assertIsNone(h['maintenance_since'](self.DESC,at+60))
   self.assertIsNone(h['maintenance_since']({'healthDescription':None},0))
 def test_window_is_bounded(self):
  import time
  for d in BRANCHES:
   h=helpers(d)
   self.assertTrue(h['maintenance_recent']({'infrastructure_outage_seen':time.time()-60}))
   self.assertFalse(h['maintenance_recent']({'infrastructure_outage_seen':time.time()-3*3600}))
   self.assertFalse(h['maintenance_recent']({}))
   self.assertTrue(h['maintenance_recent']({'infrastructure_outage_seen':True}))
 def test_failure_counted_only_after_maintenance_check(self):
  for d in BRANCHES:
   src=(ROOT/d/'controller.py').read_text()
   self.assertNotIn("parallel(stop);STATE['failures_without_progress']+=1",src,d)
   self.assertLess(src.index("      if maintenance_recent(a):"),src.index("      STATE['failures_without_progress']+=1"),d)
 def test_preempted_and_maintenance_branches_present(self):
  for d in BRANCHES:
   src=(ROOT/d/'controller.py').read_text()
   self.assertIn("elif matching.get('state')=='PREEMPTED':",src,d)
   self.assertIn("elif matching.get('health')=='UNHEALTHY_MAINTENANCE':",src,d)

if __name__=='__main__':unittest.main()
