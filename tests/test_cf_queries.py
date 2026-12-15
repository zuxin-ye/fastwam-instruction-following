import importlib.util
from pathlib import Path
import unittest
s=importlib.util.spec_from_file_location('cf',Path(__file__).parents[1]/'scripts/instruction_following/prepare_cf_queries.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class CFPanel(unittest.TestCase):
 def test_grouped_pddl_type_declaration_preserves_all_entities(self):
  parts=m.parse_bddl('(define (problem p) (:objects bowl_1 bowl_2 - bowl plate_1 - plate) (:fixtures table - table))')
  self.assertEqual(m.entity_names(parts),['bowl_1','bowl_2','plate_1','table'])
 def test_scene_identity_excludes_instruction_and_goal(self):
  a=m.parse_bddl('(define (problem p) (:objects a - bowl b - bowl) (:init (on a table)) (:language pick a) (:goal (on a b)))')
  b=dict(a);b[':language']=['pick','b'];b[':goal']=['changed']
  self.assertEqual(m.scene_identity(a),m.scene_identity(b));b[':init']=['different'];self.assertNotEqual(m.scene_identity(a),m.scene_identity(b))
 def test_pick_place_and_same_body_region_rejection(self):
  names=['bowl_1','bowl_2','plate_1','plate_2','cabinet_1']
  self.assertEqual(m.resolve_pair(['on bowl_1 plate_1','on bowl_2 plate_1'],names)[0],'Pick')
  self.assertEqual(m.resolve_pair(['on bowl_1 plate_1','on bowl_1 plate_2'],names)[0],'Place')
  self.assertIsNone(m.resolve_pair(['in bowl_1 cabinet_1_top','in bowl_1 cabinet_1_bottom'],names))
 def test_same_class_instances_do_not_receive_same_text(self):
  r={'conditions':[['on','bowl_1','plate_1'],['on','bowl_2','plate_1']],'entity_names':['bowl_1','bowl_2','plate_1'],'targets':['bowl_1','bowl_2'],'kernel':'Pick'}
  a=m.pair_prompts(r,[(20,10),(90,10)])
  self.assertNotEqual(*a);self.assertIn('left bowl',a[0]);self.assertIn('right bowl',a[1])
 def test_shared_state_and_layout_groups_merge_transitively(self):
  rows=[{'task_file':'a','scene_id':'layout1','init_file_sha256':'initA'},{'task_file':'b','scene_id':'layout2','init_file_sha256':'initA'},{'task_file':'c','scene_id':'layout2','init_file_sha256':'initB'},{'task_file':'d','scene_id':'layout3','init_file_sha256':'initC'}]
  groups=m.merge_scene_groups(rows)
  self.assertEqual(groups['a'],groups['b']);self.assertEqual(groups['b'],groups['c']);self.assertNotEqual(groups['c'],groups['d'])
 def test_scene_split_keeps_shared_scene_together(self):
  r=[{'scene_id':str(i),'kernel':'Pick'} for i in range(9)]+[{'scene_id':'0','kernel':'Place'}]
  a=m.scene_split(r);self.assertEqual(a,m.scene_split(r));self.assertEqual(len(a),9);self.assertEqual(sum(v=='scene_holdout' for v in a.values()),3)
if __name__=='__main__':unittest.main()
