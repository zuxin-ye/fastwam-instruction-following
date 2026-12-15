"""Standard-library regression tests for CF coverage, identity and paired counts."""
import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SCRIPT=Path(__file__).resolve().parents[1]/'scripts/instruction_following/compare_cf.py'
spec=importlib.util.spec_from_file_location('compare_cf',SCRIPT)
cf=importlib.util.module_from_spec(spec);spec.loader.exec_module(cf)


class CompareCFTest(unittest.TestCase):
    def fixture(self,root,step=128):
        trials=10 if step==1024 else 2
        paths={name:root/name for name in ('B','C')}
        for name,path in paths.items():
            path.mkdir()
            identity=dict(step=step,initial_state_indices=list(range(trials)),base_checkpoint_sha256='a'*64,
                          stats_sha256='b'*64,roles_sha256='c'*64,seed=42,settle=30,replan=10)
            (path/'identity.json').write_text(json.dumps(identity))
            (path/'summary.json').write_text(json.dumps(dict(status='PASS',completed=50*trials,expected=50*trials)))
            for suite,count in cf.SUITES.items():
                dest=path/suite/'trajectories';dest.mkdir(parents=True)
                for task in range(1,count+1):
                    for index in range(trials):
                        success=int(suite=='object' and task==1 and (index==0 or name=='C'))
                        record=dict(suite='libero_cf_'+suite,task_id_1based=task,episode_index=index,
                                    initial_state_sha256='d'*64,bddl_sha256='e'*64,status='COMPLETE',
                                    task_description=f'{suite}/{task}',protocol=dict(seed=42,settle=30,replan=10,max_steps=220),
                                    metrics=dict(FG=success,FS=success,BG=0,BS=0))
                        if (suite,task)==('long',9): record['full_conjunction_FS']=name=='C'
                        (dest/f'{task}_{index}.json').write_text(json.dumps(record))
        baseline=root/'episodes.csv'
        with baseline.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=['suite','task_id_1based','episode_index',*cf.METRICS]);writer.writeheader()
            for suite,count in cf.SUITES.items():
                for task in range(1,count+1):
                    for index in range(10):
                        writer.writerow(dict(suite=suite,task_id_1based=task,episode_index=index,
                                             FG=0,FS=0,BG=0,BS=0,compound_FS=0 if (suite,task)==('long',9) else ''))
        panel=root/'panel.json'
        # Two kernels may cover the same task without creating two scene groups.
        panel.write_text(json.dumps({'records':[dict(suite='libero_cf_object',task_index=0,scene_id='sceneA',split='train'),
                                                dict(suite='libero_cf_object',task_index=0,scene_id='sceneA',split='train')]}))
        return baseline,paths['B'],paths['C'],panel

    def compare(self,paths): return cf.compare(*paths)

    def test_complete_panel_scores_weights_and_key_correspondence_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            result=self.compare(self.fixture(Path(tmp)))
            self.assertEqual(result['status'],'PASS')
            self.assertEqual(result['expected_episodes_per_model'],100)
            self.assertEqual(result['overall_weighted']['models']['C']['metrics']['FS']['successes'],2)
            self.assertAlmostEqual(result['overall_weighted']['models']['C']['metrics']['FS']['rate'],.02)
            self.assertAlmostEqual(result['four_suite_equal_weight']['C']['FS']['rate'],.025)
            pair=result['overall_weighted']['paired_changes']
            self.assertEqual(pair['C-B']['metrics']['FS']['gains'],1)
            self.assertEqual(pair['B-A']['metrics']['FS']['gains'],1)
            self.assertIn('UNKNOWN',pair['B-A']['pairing'])
            self.assertEqual(result['scene_grouping']['status'],'PARTIAL')
            self.assertEqual(result['scene_grouping']['groups']['sceneA']['models']['C']['expected_episodes'],2)
            self.assertEqual(result['per_suite']['long']['models']['C']['metrics']['compound_FS']['successes'],2)

    def test_final_1024_automatically_uses_ten_initial_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            result=self.compare(self.fixture(Path(tmp),1024))
            self.assertEqual(result['expected_episodes_per_model'],500)
            self.assertEqual(result['initial_state_indices'],list(range(10)))
            self.assertEqual(result['status'],'PASS')

    def test_missing_or_incomplete_episodes_never_mark_complete(self):
        for mode in ('missing','incomplete'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as tmp:
                paths=self.fixture(Path(tmp));p=paths[2]/'object/trajectories/1_0.json'
                if mode=='missing': p.unlink()
                else:
                    row=json.loads(p.read_text());row['status']='INCOMPLETE';p.write_text(json.dumps(row))
                result=self.compare(paths)
                self.assertEqual(result['status'],'INCOMPLETE')
                self.assertEqual(result['overall_weighted']['paired_changes']['C-B']['metrics']['FS']['n'],99)

    def test_state_bddl_prompt_and_protocol_mismatch_are_rejected(self):
        for field,value in [('initial_state_sha256','f'*64),('bddl_sha256','f'*64),('task_description','wrong'),
                            ('protocol',dict(seed=43,settle=30,replan=10,max_steps=220))]:
            with self.subTest(field=field),tempfile.TemporaryDirectory() as tmp:
                paths=self.fixture(Path(tmp));p=paths[2]/'object/trajectories/1_0.json'
                row=json.loads(p.read_text());row[field]=value;p.write_text(json.dumps(row))
                with self.assertRaisesRegex(ValueError,'pairing'):
                    self.compare(paths)

    def test_new_long9_missing_conjunction_is_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths=self.fixture(Path(tmp));p=paths[2]/'long/trajectories/9_0.json'
            row=json.loads(p.read_text());row.pop('full_conjunction_FS');p.write_text(json.dumps(row))
            result=self.compare(paths)
            self.assertEqual(result['status'],'INCOMPLETE')
            self.assertEqual(result['coverage']['missing_Long9_conjunction']['C'],[['long',9,0]])

    def test_duplicate_baseline_and_evaluation_rows_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths=self.fixture(Path(tmp));p=paths[1]/'object/trajectories/1_0.json'
            p.with_name('duplicate.json').write_text(p.read_text())
            with self.assertRaisesRegex(ValueError,'Duplicate evaluated'):
                self.compare(paths)
        with tempfile.TemporaryDirectory() as tmp:
            paths=self.fixture(Path(tmp));text=paths[0].read_text();paths[0].write_text(text+text.splitlines()[1]+'\n')
            with self.assertRaisesRegex(ValueError,'Duplicate baseline'):
                self.compare(paths)

    def test_missing_panel_groups_and_baseline_compound_remain_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths=self.fixture(Path(tmp));paths[3].write_text('{}')
            with paths[0].open(newline='') as stream: rows=list(csv.DictReader(stream))
            for row in rows:row['compound_FS']=''
            with paths[0].open('w',newline='') as stream:
                w=csv.DictWriter(stream,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
            result=self.compare(paths)
            self.assertEqual(result['scene_grouping']['status'],'UNKNOWN')
            self.assertIsNone(result['overall_weighted']['models']['A']['metrics']['compound_FS']['rate'])
            self.assertEqual(result['overall_weighted']['paired_changes']['B-A']['metrics']['compound_FS']['n'],0)


if __name__=='__main__':unittest.main()
