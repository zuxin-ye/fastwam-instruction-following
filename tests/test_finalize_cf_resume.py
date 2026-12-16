"""No-GPU integrity, concurrency and restart checks for merged CF finalization."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SCRIPT=Path(__file__).resolve().parents[1]/'scripts/instruction_following/finalize_cf_resume.py'
spec=importlib.util.spec_from_file_location('finalize_cf_resume',SCRIPT)
f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)


class FinalizeCFResumeTest(unittest.TestCase):
    def fixture(self,root):
        queue=root/'queue';queue.mkdir()
        for arm in ('B','C'):
            dest=queue/'merged'/f'{arm}-1024';dest.mkdir(parents=True)
            identity=dict(step=1024,initial_state_indices=list(range(10)),base_checkpoint_sha256='a'*64,
                          stats_sha256='b'*64,roles_sha256='c'*64,seed=42,settle=30,replan=10)
            (dest/'identity.json').write_text(json.dumps(identity))
            for key,trajectory,video in f.episode_paths(dest):
                trajectory.parent.mkdir(parents=True,exist_ok=True);video.parent.mkdir(parents=True,exist_ok=True)
                video.write_bytes(f'test-video:{arm}:{key}'.encode())
                record=dict(suite='libero_cf_'+key[0],task_id_1based=key[1],episode_index=key[2],
                            status='COMPLETE',metrics=dict(FG=0,FS=0,BG=0,BS=0),
                            initial_state_sha256='d'*64,bddl_sha256='e'*64,
                            protocol=dict(seed=42,settle=30,replan=10,max_steps=220),task_description=str(key[:2]),
                            video='videos/'+video.name,video_sha256=f.digest(video))
                if key[:2]==('long',9):
                    record.update(full_conjunction_FS=False,compound_limit='OR-termination censoring',
                                  per_condition=[dict(condition=c,success=False,touched=False) for c in f.LONG9_PREDICATES])
                trajectory.write_text(json.dumps(record))
        baseline=root/'episodes.csv'
        with baseline.open('w',newline='') as stream:
            names=['suite','task_id_1based','episode_index','FG','FS','BG','BS','compound_FS']
            writer=csv.DictWriter(stream,fieldnames=names);writer.writeheader()
            for key,_,_ in f.episode_paths(queue/'merged/B-1024'):
                writer.writerow(dict(suite=key[0],task_id_1based=key[1],episode_index=key[2],FG=0,FS=0,BG=0,BS=0,
                                     compound_FS=0 if key[:2]==('long',9) else ''))
        panel=root/'panel.json';panel.write_text('{}')
        return queue,baseline,panel

    def test_incomplete_is_successful_noop_without_summaries_or_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            queue=Path(tmp)/'queue'
            result=f.finalize(queue,Path(tmp)/'absent.csv',Path(tmp)/'absent-panel.json')
            self.assertEqual(result['status'],'WAITING')
            self.assertFalse(list(queue.rglob('summary.json')))
            self.assertFalse(list(queue.glob('finalize-failure-*.json')))
            self.assertFalse((queue/'.finalize-1024.lock').exists())

    def test_other_owner_lock_is_never_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            queue=Path(tmp);lock=queue/'.finalize-1024.lock';lock.mkdir();(lock/'owner.json').write_text('other host')
            self.assertEqual(f.finalize(queue,'missing','missing')['status'],'BUSY')
            self.assertEqual((lock/'owner.json').read_text(),'other host')

    def test_complete_publish_and_repeated_call_are_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=self.fixture(Path(tmp));queue=args[0]
            first=f.finalize(*args)
            self.assertEqual(first['published_files'],11)
            path=queue/'comparison-1024.json';before=path.read_bytes()
            second=f.finalize(*args)
            self.assertEqual(second['published_files'],0)
            self.assertEqual(path.read_bytes(),before)
            result=json.loads(before);self.assertEqual(result['status'],'PASS')
            self.assertEqual(result['expected_episodes_per_model'],500)
            self.assertEqual(result['sources']['B_identity']['path'],str((queue/'merged/B-1024/identity.json').resolve()))
            summary=json.loads((queue/'merged/B-1024/long/summary.json').read_text())
            self.assertEqual(summary['long9_conjunction']['n'],10)
            self.assertIn('OR termination',summary['limitations'])

    def test_video_tampering_leaves_failure_and_no_summaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=self.fixture(Path(tmp));q=args[0]
            (q/'merged/C-1024/object/videos/task_01_init_00.mp4').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'SHA256'):
                f.finalize(*args)
            self.assertEqual(len(list(q.glob('finalize-failure-*.json'))),1)
            self.assertFalse(list(q.rglob('summary.json')))
            self.assertFalse((q/'.finalize-1024.lock').exists())

    def test_duplicate_key_and_long9_false_conjunction_are_rejected(self):
        for mode in ('duplicate','conjunction'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as tmp:
                args=self.fixture(Path(tmp));q=args[0];root=q/'merged/C-1024'
                if mode=='duplicate':
                    source=root/'object/trajectories/task_01_init_00.json'
                    source.with_name('extra.json').write_text(source.read_text())
                else:
                    source=root/'long/trajectories/task_09_init_00.json'
                    row=json.loads(source.read_text());row['full_conjunction_FS']=True;source.write_text(json.dumps(row))
                with self.assertRaises(ValueError):f.finalize(*args)
                self.assertFalse(list(q.rglob('summary.json')))

    def test_pair_mismatch_is_detected_before_any_summary_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=self.fixture(Path(tmp));q=args[0]
            path=q/'merged/C-1024/object/trajectories/task_01_init_00.json'
            row=json.loads(path.read_text());row['initial_state_sha256']='f'*64;path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError,'pairing'):f.finalize(*args)
            self.assertFalse(list(q.rglob('summary.json')))

    def test_interrupted_publication_can_resume_without_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=self.fixture(Path(tmp));q=args[0]
            real=f.publish_once
            def interrupt(path,value):
                if Path(path).resolve()==(q/'merged/C-1024/summary.json').resolve():raise OSError('simulated publish interruption')
                return real(path,value)
            with patch.object(f,'publish_once',side_effect=interrupt),self.assertRaisesRegex(OSError,'interruption'):
                f.finalize(*args)
            existing=q/'merged/B-1024/summary.json';before=existing.read_bytes()
            self.assertFalse((q/'comparison-1024.json').exists())
            result=f.finalize(*args)
            self.assertEqual(result['status'],'FINALIZED')
            self.assertEqual(existing.read_bytes(),before)
            self.assertTrue(list(q.glob('finalize-failure-*.json')))

    def test_different_existing_summary_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=self.fixture(Path(tmp));q=args[0]
            existing=q/'merged/B-1024/object/summary.json';existing.write_text('{"keep":"old evidence"}')
            before=existing.read_bytes()
            with self.assertRaisesRegex(ValueError,'overwrite'):f.finalize(*args)
            self.assertEqual(existing.read_bytes(),before)
            self.assertFalse((q/'comparison-1024.json').exists())


if __name__=='__main__':unittest.main()
