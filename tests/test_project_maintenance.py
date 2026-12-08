"""Check that maintenance failures remain visible without model dependencies."""
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('maintenance', ROOT/'scripts/instruction_following/check_project.py')
maintenance = importlib.util.module_from_spec(spec)
spec.loader.exec_module(maintenance)


class MaintenanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for name in ['README.md', 'README_zh.md', 'AGENTS.md', 'LICENSE']:
            shutil.copyfile(ROOT/name, self.root/name)
        for name in ['docs', 'results', 'scripts', 'configs']:
            shutil.copytree(ROOT/name, self.root/name)
        # The shared plan is tracked; private .agents contents remain excluded.
        plan = self.root/'.agents/plans/PLAN.md'
        plan.parent.mkdir(parents=True)
        shutil.copyfile(ROOT/'.agents/plans/PLAN.md', plan)

    def test_archived_evidence_and_links_are_consistent(self):
        self.assertEqual(maintenance.check(self.root), [])

    def test_missing_translation_is_reported(self):
        (self.root/'docs/DESIGN_zh.md').unlink()
        self.assertTrue(any('Missing translation' in e for e in maintenance.check(self.root)))

    def test_edited_suite_score_does_not_pass(self):
        p = self.root/'results/libero_cf_baseline/suite_metrics.json'
        data = json.loads(p.read_text())
        data['suites'][0]['faithful_success'] += 1
        p.write_text(json.dumps(data))
        errors = maintenance.check(self.root)
        self.assertTrue(any('inconsistent faithful_success' in e for e in errors))
        self.assertTrue(any('E002 index mismatch' in e for e in errors))

    def test_broken_evidence_reference_is_reported(self):
        p = self.root/'results/experiment_index.csv'
        p.write_text(p.read_text().replace('docs/research_log.md', 'docs/missing.md'))
        self.assertTrue(any('Missing indexed evidence' in e for e in maintenance.check(self.root)))


if __name__ == '__main__':
    unittest.main()
