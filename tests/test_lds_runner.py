"""CPU-only guard tests for run identity and complete-state resumption."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/instruction_following/train_lds.py'
spec = importlib.util.spec_from_file_location('train_lds', SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class RunnerGuardsTest(unittest.TestCase):
    def test_changed_preencoded_data_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'sample.pt'
            data.write_bytes(b'original trusted data')
            entry = {'path': 'sample.pt', 'sha256': runner.sha256_file(data)}
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps({'trajectory_samples': [entry], 'localization_samples': [entry]}))
            result, _ = runner.load_manifest(manifest)
            self.assertEqual(result['trajectory_samples'][0]['resolved_path'], str(data.resolve()))
            data.write_bytes(b'changed data')
            with self.assertRaisesRegex(ValueError, 'changed sample'):
                runner.load_manifest(manifest)

    def test_empty_localization_cannot_masquerade_as_complete_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'manifest.json'
            path.write_text(json.dumps({'trajectory_samples': [], 'localization_samples': []}))
            with self.assertRaises(ValueError):
                runner.load_manifest(path)

    def test_resume_requires_matching_identity_config_and_complete_state(self):
        identity = {'manifest_sha256': 'abc', 'base_checkpoint_sha256': 'def'}
        config = {'rank': 4}
        complete = dict(schema_version=1, next_step=1, identity=identity, training_config=config,
                        trainable_state={}, optimizer={}, scheduler={}, rng={}, probe={})
        runner.validate_resume(complete, identity, config)
        for key in ('trainable_state', 'optimizer', 'scheduler', 'rng', 'probe'):
            incomplete = copy.deepcopy(complete)
            del incomplete[key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'Incomplete'):
                runner.validate_resume(incomplete, identity, config)
        with self.assertRaisesRegex(ValueError, 'identity'):
            runner.validate_resume(complete, {**identity, 'manifest_sha256': 'changed'}, config)
        with self.assertRaisesRegex(ValueError, 'configuration'):
            runner.validate_resume(complete, identity, {'rank': 8})

    def test_native_stream_is_independent_of_c_localization_calls(self):
        before = [runner.random_stream_seed(42, 'native', i) for i in range(20)]
        for i in range(200):
            runner.random_stream_seed(42, 'localization', i)
        after = [runner.random_stream_seed(42, 'native', i) for i in range(20)]
        self.assertEqual(before, after)
        self.assertEqual(len(set(before)), len(before))
        self.assertNotEqual(before[0], runner.random_stream_seed(42, 'localization', 0))
        self.assertNotEqual(before[0], runner.random_stream_seed(43, 'native', 0))

    def test_b_manifest_needs_native_samples_but_no_localization(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); sample=root/'native.pt'; sample.write_bytes(b'trusted')
            manifest=root/'manifest.json'
            manifest.write_text(json.dumps({'trajectory_samples':[{'path':sample.name,'sha256':runner.sha256_file(sample)}]}))
            value,_=runner.load_manifest(manifest,require_localization=False)
            self.assertEqual(value['localization_samples'],[])
            with self.assertRaises(ValueError):
                runner.load_manifest(manifest)

    def test_historical_resume_requires_explicit_coarse_legacy_mode(self):
        config={"rank":4,"layers":[4,14,24],"lambda_localization":0.25}
        saved=dict(schema_version=1,next_step=50,identity={},training_config=config,
                   trainable_state={},optimizer={},scheduler={},rng={},probe={})
        runner.validate_resume(saved,{},dict(config,head_subcells=1,random_stream="legacy",sample_order="manifest_cyclic_v1"))
        with self.assertRaisesRegex(ValueError,"configuration"):
            runner.validate_resume(saved,{},dict(config,head_subcells=4,random_stream="per_update_v1",sample_order="manifest_cyclic_v1"))

    def test_attempts_do_not_overwrite_each_other(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = runner.allocate_attempt(tmp)
            (first / 'evidence.txt').write_text('keep')
            second = runner.allocate_attempt(tmp)
            self.assertNotEqual(first, second)
            self.assertEqual((first / 'evidence.txt').read_text(), 'keep')


if __name__ == '__main__':
    unittest.main()
