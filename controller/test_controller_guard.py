import json, tempfile, unittest
from pathlib import Path

import controller_guard as g


class GuardTest(unittest.TestCase):
  def test_preflight_exits_78_and_records_missing(self):
    with tempfile.TemporaryDirectory() as d:
      (Path(d) / 'plan.json').write_text('{}')
      guard = g.Guard(d, 'x.service', required=['plan.json', 'publish_checkpoint.py', '../shared.py'])
      with self.assertRaises(SystemExit) as cm:
        guard.preflight()
      self.assertEqual(cm.exception.code, g.EXIT_PREFLIGHT)
      ident = json.loads((Path(d) / 'controller-identity.json').read_text())
      self.assertEqual(ident['preflight_missing'], ['publish_checkpoint.py', '../shared.py'])

  def test_preflight_passes_and_tick_restarts_on_change(self):
    with tempfile.TemporaryDirectory() as d:
      (Path(d) / 'plan.json').write_text('{}'); (Path(d) / 'a.py').write_text('x=1')
      guard = g.Guard(d, 'x.service', required=['plan.json'])
      guard.preflight(); guard.tick()
      ident = json.loads((Path(d) / 'controller-identity.json').read_text())
      self.assertNotIn('preflight_missing', ident); self.assertEqual(ident['code_sha'], guard.sha)
      (Path(d) / 'test_a.py').write_text('ignored'); (Path(d) / 'state.json').write_text('{}')
      guard.tick()
      (Path(d) / 'a.py').write_text('x=2')
      with self.assertRaises(SystemExit) as cm:
        guard.tick()
      self.assertEqual(cm.exception.code, g.EXIT_CODE_CHANGED)
      self.assertIn('restart', json.loads((Path(d) / 'controller-identity.json').read_text()))

  def test_guard_module_itself_is_watched(self):
    with tempfile.TemporaryDirectory() as d:
      self.assertIn(str(Path(g.__file__)), [str(w) for w in g.Guard(d, 'x').watch])


if __name__ == '__main__':
  unittest.main()
