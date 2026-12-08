"""Geometry and instruction-switch contracts for real-data LDS preparation."""
import importlib.util
from pathlib import Path
import unittest

try:
    import numpy as np
except ImportError:
    np = None

spec = importlib.util.spec_from_file_location("prepare_lds_data", Path(__file__).parents[1]/"scripts/instruction_following/prepare_lds_data.py")
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


@unittest.skipIf(np is None,"numpy required for data geometry checks")
class LDSDataGeometry(unittest.TestCase):
    def test_segmentation_color_arithmetic_does_not_overflow_uint8(self):
        rgb=np.asarray([[[255,255,255],[1,2,3]]],dtype=np.uint8)
        ids=prepare.segmentation_color_ids(rgb)
        self.assertEqual(int(ids[0,0]),16777215)
        self.assertEqual(int(ids[0,1]),1+2*256+3*65536)

    def test_switch_instruction_switches_target_without_changing_valid_region(self):
        seg=np.zeros((224,224),dtype=np.int32)
        seg[20:40,30:60]=3
        seg[100:130,140:170]=7
        ids={"soup":3,"milk":7}
        a,b,valid=prepare.instance_masks(seg,ids,"soup",list(ids))
        c,d,valid2=prepare.instance_masks(seg,ids,"milk",list(ids))
        self.assertTrue(np.array_equal(a,d))
        self.assertTrue(np.array_equal(b,c))
        self.assertTrue(np.array_equal(valid,valid2))
        self.assertFalse((a & b).any())
        self.assertFalse(valid[:,224:].any())
        self.assertFalse(valid[0,0])

    def test_missing_or_invisible_target_is_rejected(self):
        seg=np.zeros((224,224),dtype=np.int32)
        with self.assertRaises(ValueError):prepare.instance_masks(seg,{"soup":3},"soup",["soup"])
        with self.assertRaises(ValueError):prepare.instance_masks(seg,{"soup":3},"milk",["soup"])


if __name__ == "__main__":unittest.main()
