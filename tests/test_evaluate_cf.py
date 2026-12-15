import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/instruction_following'))
from evaluate_cf import check_adapter_keys
from evaluate_cf_worker import score,load_roles,long9_conjunction

class EvaluateCFTest(unittest.TestCase):
    def test_long9_requires_both_predicates(self):
        per={'turnon flat_stove_1':{'success':True},'on akita_black_bowl_1 flat_stove_1_cook_region':{'success':False}}
        self.assertFalse(long9_conjunction(per))
        per['on akita_black_bowl_1 flat_stove_1_cook_region']['success']=True
        self.assertTrue(long9_conjunction(per))
    def test_old_done_never_substitutes_faithful_success(self):
        role={'faithful_condition':'new','biased_condition':'old'}
        per={'new':{'success':False,'touched':False},'old':{'success':True,'touched':True}}
        self.assertEqual(score(['new','old'],per,role),dict(FG=False,FS=False,BG=True,BS=True))
    def test_missing_condition_is_not_failure_or_success(self):
        with self.assertRaises(ValueError): score(['a','b'],{'a':{}},{'faithful_condition':'a','biased_condition':'b'})
    def test_adapter_scope_cannot_leak_base_parameters(self):
        check_adapter_keys({'video.lora_A'},{'video.lora_A':0,'grounding_heads.9.weight':0})
        with self.assertRaises(ValueError):check_adapter_keys({'video.lora_A'},{'video.lora_A':0,'action.weight':0})
        with self.assertRaises(ValueError):check_adapter_keys({'video.lora_A'},{})
    def test_archive_has_exact_fifty_task_roles(self):
        roles=ROOT/'results/libero_cf_baseline/per_task_metrics.csv'
        self.assertEqual(sum(len(load_roles(roles,s)) for s in ['object','spatial','long','ood']),50)
if __name__=='__main__':unittest.main()
