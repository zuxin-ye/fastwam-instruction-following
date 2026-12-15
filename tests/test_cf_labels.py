"""CF prompt regression checks for ambiguous metadata and camera orientation."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts/instruction_following"))
from finalize_cf_labels import prompt_for, retain
sys.path.pop(0)


class CFLabels(unittest.TestCase):
    def test_subject_from_faithful_condition(self):
        r = dict(suite="libero_cf_long", task_index=9, pair_member=0, kernel="Pick",
                 prompt="put the wine bottle on the top of the drawer", target_object="cream_cheese_1")
        role = dict(instruction="put the cream cheese on top of the cabinet",
                    faithful_condition="on cream_cheese_1 wooden_cabinet_1_top_side")
        self.assertEqual(prompt_for(r, role, {}), role["instruction"])
        with self.assertRaises(ValueError):
            prompt_for(dict(r, target_object="wine_bottle_1"), role, {})

    def test_scene_left_is_not_camera_left(self):
        r = dict(suite="libero_cf_long", task_index=4, pair_member=0, kernel="Place",
                 target_object="plate_1")
        self.assertTrue(retain(r))
        self.assertFalse(retain(dict(r, kernel="Pick")))
        self.assertFalse(retain(dict(r, task_index=1)))
        self.assertIn("left plate", prompt_for(r, {}, {"plate_1": "living_room_table_plate_left_region"}))
        with self.assertRaises(ValueError):
            prompt_for(r, {}, {"plate_1": "living_room_table_plate_right_region"})

    def test_spatial_reference_uses_specific_body(self):
        r = dict(suite="libero_cf_spatial", task_index=0, pair_member=1, kernel="Pick",
                 target_object="akita_black_bowl_1")
        role = dict(biased_condition="on akita_black_bowl_1 plate_1")
        init = dict(akita_black_bowl_1="main_table_between_plate_ramekin_region")
        self.assertIn("between the plate and the ramekin", prompt_for(r, role, init))
