import json, tempfile, unittest
from pathlib import Path

import preflight

HERE = Path(__file__).resolve().parent


class PreflightTest(unittest.TestCase):
  def test_missing_names_each_absent_file(self):
    with tempfile.TemporaryDirectory() as d:
      for f in ['plan.json', 'controller.py', 'recipe-files.json']:
        (Path(d) / f).write_text('x')
      self.assertEqual(preflight.missing('gemma_grpo_stopturn4096', d), ['publish_checkpoint.py'])
      (Path(d) / 'publish_checkpoint.py').write_text('x')
      self.assertEqual(preflight.missing('gemma_grpo_stopturn4096', d), [])
      self.assertEqual(preflight.missing('gemma_grpo', Path(d) / 'nope'), ['<root directory>'])

  def test_child_preflight_gaps_clear_once_files_exist(self):
    with tempfile.TemporaryDirectory() as d:
      self.assertEqual(preflight.child_preflight_gaps(d), [])
      (Path(d) / 'controller-identity.json').write_text(json.dumps({'preflight_missing': ['publish_checkpoint.py', 'plan.json']}))
      self.assertEqual(preflight.child_preflight_gaps(d), ['publish_checkpoint.py', 'plan.json'])
      (Path(d) / 'plan.json').write_text('{}')
      self.assertEqual(preflight.child_preflight_gaps(d), ['publish_checkpoint.py'])

  def test_unknown_kind_requires_nothing(self):
    with tempfile.TemporaryDirectory() as d:
      self.assertEqual(preflight.missing('something_new', d), [])

  def test_every_registered_workload_passes(self):
    config = json.loads((HERE / 'config.json').read_text())
    self.assertEqual(preflight.check_config(config), {})

  def test_fingerprint_tracks_source_changes_only(self):
    with tempfile.TemporaryDirectory() as d:
      (Path(d) / 'a.py').write_text('print(1)')
      before = preflight.code_fingerprint(d)
      (Path(d) / 'test_a.py').write_text('irrelevant')
      (Path(d) / 'status.json').write_text('{}')
      self.assertEqual(preflight.code_fingerprint(d), before)
      (Path(d) / 'a.py').write_text('print(2)')
      self.assertNotEqual(preflight.code_fingerprint(d), before)


if __name__ == '__main__':
  unittest.main()
