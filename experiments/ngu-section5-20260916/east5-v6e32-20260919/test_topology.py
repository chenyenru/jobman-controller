import unittest,json
from pathlib import Path
from topology import topology,resolved_protocol
from test_multihost import BatchQueue,group
class TopologyTests(unittest.TestCase):
 def test_v5p_keeps_logical_update_and_precision(self):
  p=json.loads((Path(__file__).parent/'protocol.json').read_text());q=resolved_protocol(p,topology('v5p-32'))
  self.assertEqual(q['trainer']['ici_data_parallelism']*q['trainer']['ici_tensor_parallelism'],16)
  self.assertEqual(q['trainer']['per_device_batch_size']*16,8)
  for k in p:
   if k!='trainer':self.assertEqual(p[k],q[k])
  for k in p['trainer']:
   if k not in {'ici_data_parallelism','ici_tensor_parallelism','ici_fsdp_parallelism','per_device_batch_size'}:self.assertEqual(p['trainer'][k],q['trainer'][k])
 def test_four_rollout_workers_still_accept_eight_groups(self):
  q=BatchQueue(35)
  for wave in range(2):
   work=[q.task()['cursor'] for _ in range(4)]
   for cursor in reversed(work):q.result(cursor,group(cursor))
  self.assertEqual(len(q.accepted),8);self.assertEqual(sum(len(x['completions']) for x in q.accepted),128);self.assertEqual(q.next_cursor,43)
 def test_original_layout_preserved_and_unknown_rejected(self):
  self.assertEqual(topology('v6e-32')['workers'],8)
  with self.assertRaises(ValueError):topology('v5p-64')
if __name__=='__main__':unittest.main()
