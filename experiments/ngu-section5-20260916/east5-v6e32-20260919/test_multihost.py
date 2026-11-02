import ast,unittest
from pathlib import Path
s=ast.parse((Path(__file__).parent/'broker.py').read_text());node=next(n for n in s.body if isinstance(n,ast.ClassDef) and n.name=='BatchQueue');scope={};exec(compile(ast.Module(body=[node],type_ignores=[]),'queue','exec'),scope);BatchQueue=scope['BatchQueue']
def group(cursor,hits=8):return {'cursor':cursor,'completions':[{'correct':i<hits} for i in range(16)]}
class Tests(unittest.TestCase):
 def test_out_of_order_results_keep_sequential_dataset_cursor(self):
  q=BatchQueue(41)
  for _ in range(12):q.task()
  for i in reversed(range(41,53)):q.result(i,group(i,0 if i in [42,45] else 8))
  self.assertEqual([g['cursor'] for g in q.accepted],[41,43,44,46,47,48,49,50]);self.assertEqual(q.next_cursor,51)
  self.assertTrue(q.task()['done'])
 def test_straggler_has_bounded_speculation(self):
  q=BatchQueue(0)
  for _ in range(16):q.task()
  self.assertTrue(q.task()['wait'])
 def test_invalid_assignment_and_group_rejected(self):
  q=BatchQueue(1)
  with self.assertRaises(ValueError):q.result(1,group(1))
  q.task()
  with self.assertRaises(ValueError):q.result(1,{'completions':[]})
 def test_sampling_metrics_count_rejected_groups_in_scan_order(self):
  q=BatchQueue(0)
  for _ in range(14):q.task()
  hits={1:16,3:0,5:16,7:0,9:16}
  for i in range(14):q.result(i,group(i,hits.get(i,4)))
  # Mixed cursors 0,2,4,6,8,10,11,12 fill the batch at cursor 12; cursor 13 arrives but is never scanned.
  m=q.sampling_metrics()
  self.assertEqual((m['sampling/scanned_groups'],m['sampling/all_correct_groups'],m['sampling/all_wrong_groups'],m['sampling/mixed_groups']),(13,3,2,8))
  self.assertEqual(m['sampling/scanned_groups'],q.next_cursor-q.start)
  self.assertAlmostEqual(m['sampling/solve_rate'],(3*16+8*4)/(13*16))
  self.assertAlmostEqual(m['sampling/all_correct_fraction'],3/13)
 def test_sampling_metrics_empty_before_scan(self):
  self.assertEqual(BatchQueue(5).sampling_metrics(),{})
if __name__=='__main__':unittest.main()
