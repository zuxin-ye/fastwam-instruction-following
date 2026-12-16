from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).parents[1]/"scripts/instruction_following"))
from cf_queue import claim, protocol, publish, stem


class ResumeQueueTests(unittest.TestCase):
    def test_eight_claimants_no_duplicate_or_cross_arm_conflict(self):
        with tempfile.TemporaryDirectory() as directory:
            q = Path(directory)
            (q/"claims").mkdir()
            for arm in "BC":
                dest = q/"merged"/(arm+"-1024")/"spatial"/"trajectories"
                dest.mkdir(parents=True)
                (dest/(stem(5, 2)+".json")).touch()
            def take(i):
                return claim(q, "BC"[i%2], "spatial", 5, list(range(2,10)), {"worker":i})
            with ThreadPoolExecutor(8) as ex:
                results = list(ex.map(take, range(8)))
            for arms in (results[::2],results[1::2]):
                self.assertEqual([r for r in arms if r], [list(range(3,10))])
            self.assertEqual(take(0), [])

    def test_publication_verifies_video_and_rejects_replacement(self):
        with tempfile.TemporaryDirectory() as directory:
            src = Path(directory)/"src"
            dst = Path(directory)/"dst"
            for path in (src,dst):
                (path/"trajectories").mkdir(parents=True)
                (path/"videos").mkdir()
            name = stem(5,2)
            video = "videos/"+name+".mp4"
            row = dict(suite="libero_cf_spatial", task_id_1based=5, episode_index=2,
                       protocol=protocol("spatial"),task_description="lift",
                       status="COMPLETE", steps=[1],video=video,
                       video_sha256=hashlib.sha256(b"complete").hexdigest(),
                       bddl_sha256="id",initial_state_sha256="obs")
            (src/"trajectories"/(name+".json")).write_text(json.dumps(row))
            args = src,dst,"spatial",5,2,{"instruction":"lift"}
            (src/video).write_bytes(b"partial")
            with self.assertRaises(ValueError):
                publish(*args)
            self.assertFalse((dst/video).exists())
            (src/video).write_bytes(b"complete")
            self.assertEqual(publish(*args),row)
            with self.assertRaises(FileExistsError):
                publish(*args)
            self.assertEqual((dst/video).read_bytes(),b"complete")
