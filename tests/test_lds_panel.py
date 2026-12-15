"""Release sampling and fine-cell target invariants."""
import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).parents[1] / "scripts/instruction_following"
sys.path.insert(0, str(ROOT))
from prepare_native_panel import schedule
sys.path.pop(0)


class NativePanelTests(unittest.TestCase):
    def test_nested_balanced_windows(self):
        groups = {(s, t): [{"episode_index": i, "length": 33 + i} for i in range(30)]
                  for s in range(4) for t in range(10)}
        entries = schedule(groups, 1024, 42)
        self.assertEqual(entries[:128], schedule(groups, 128, 42))
        self.assertEqual(len({(k, ep["episode_index"]) for k, ep, _ in entries}), 1024)
        for k in groups:
            self.assertIn(sum(row[0] == k for row in entries), [25, 26])
        self.assertTrue(all(0 <= start <= ep["length"]-33 for _, ep, start in entries))
        with self.assertRaises(ValueError):
            schedule(groups, 1201, 42)

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"), "torch required")
    def test_subcells_and_camera(self):
        import numpy as np
        spec = importlib.util.spec_from_file_location("precompute_lds", ROOT / "precompute_lds.py")
        encoder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(encoder)
        a = np.zeros((224, 448), bool)
        b = a.copy()
        a[:8, 8:16] = True
        b[16:24, :8] = True
        sample = encoder.grounding_labels(a, b, (7, 14))
        w = sample["grounding_weight"]
        self.assertEqual(tuple(w.shape), (1, 28, 56))
        self.assertAlmostEqual(float(w[0,0,1]), .50)
        self.assertAlmostEqual(float(w[0,2,0]), .45)
        self.assertAlmostEqual(float(w.sum()), 1., places=5)
        self.assertFalse(w[:,:,28:].any().item())
        self.assertEqual(sample["grounding_target"][0,0,1].item(), 1.)
        a[:8, 300:320] = True
        with self.assertRaises(ValueError):
            encoder.grounding_labels(a,b,(7,14))
