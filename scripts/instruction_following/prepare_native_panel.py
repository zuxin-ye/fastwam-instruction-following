"""Build the shared B/C window schedule from the pinned four-suite LeRobot v3 release."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random

from prepare_lds_data import REPO, digest, join_cameras, read_video_frames

REVISION = "ee018b997c430bb12b5bf3c892d744798c5a2f91"
SUITES = ("10", "goal", "object", "spatial")
CAMERAS = ("observation.images.image", "observation.images.wrist_image")


def schedule(groups, count, seed):
    """Balanced shuffled rounds. Sample without replacement within each task."""
    rng = random.Random(seed)
    pools = {k: list(v) for k, v in sorted(groups.items())}
    for pool in pools.values():
        rng.shuffle(pool)
    plan = []
    while len(plan) < count:
        keys = [k for k, pool in pools.items() if pool]
        if not keys:
            raise ValueError("Insufficient independent episodes")
        rng.shuffle(keys)
        for k in keys:
            ep = pools[k].pop()
            start = rng.randrange(ep["length"] - 32)
            plan.append((k, ep, start))
            if len(plan) == count:
                break
    return plan


def load_suite(root):
    import pyarrow.parquet as pq
    info = json.loads((root / "meta/info.json").read_text())
    episodes = pq.read_table(sorted((root / "meta/episodes").rglob("*.parquet"))).to_pylist()
    tasks = {t["task_index"]: t.get("task") or t["__index_level_0__"]
             for t in pq.read_table(root / "meta/tasks.parquet").to_pylist()}
    cols = ["episode_index", "frame_index", "task_index", "action", "observation.state"]
    rows = pq.read_table(sorted((root / "data").rglob("*.parquet")), columns=cols)
    if len(episodes) != info["total_episodes"] or len(rows) != info["total_frames"] or len(tasks) != 10:
        raise ValueError(f"Incomplete dataset: {root}")
    groups = defaultdict(list)
    for ep in episodes:
        if ep["length"] < 33:
            continue
        idx = ep["dataset_from_index"]
        task = rows.column("task_index")[idx].as_py()
        if ep["tasks"] != [tasks[task]] or ep["dataset_to_index"] != idx + ep["length"]:
            raise ValueError("Episode identity or task text mismatch")
        groups[task].append(ep)
    return root, info, groups, rows


def window(job):
    import numpy as np
    i, entry, dataset, output = job
    (suite, task), ep, start = entry
    root, info, _, table = dataset
    eid = int(ep["episode_index"])
    rows = table.slice(ep["dataset_from_index"] + start, 33).to_pylist()
    if len(rows) != 33 or any((r["episode_index"], r["task_index"], r["frame_index"]) !=
                             (eid, task, start + j) for j, r in enumerate(rows)):
        raise ValueError("Window crossing trajectory or task boundary")
    action = np.asarray([r["action"] for r in rows[:32]], dtype=np.float32)
    state = np.asarray(rows[0]["observation.state"], dtype=np.float32)
    if action.shape != (32, 7) or state.shape != (8,) or not (
            np.isfinite(action).all() and np.isfinite(state).all()):
        raise ValueError("Invalid control sample")
    cams = []
    frame_ids = start + np.arange(0, 33, 4)
    for cam in CAMERAS:
        prefix = f"videos/{cam}/"
        path = root / info["video_path"].format(video_key=cam, chunk_index=ep[prefix+"chunk_index"],
                                                file_index=ep[prefix+"file_index"])
        times = ep[prefix+"from_timestamp"] + frame_ids / info["fps"]
        cams.append(read_video_frames(path, times, info["fps"]))
    rgb = np.stack([join_cameras(a, b) for a, b in zip(*cams)])
    prompt = ep["tasks"][0]
    name = f"{suite}_{task:02d}_{eid:04d}_{start:04d}.npz"
    path = output / name
    with path.open("xb") as stream:
        np.savez(stream, video=rgb, action_raw=action, proprio_raw=state,
                 source_frame_indices=frame_ids, prompt=prompt)
    return i, dict(path=name, sha256=digest(path), suite=suite, task_index=task,
                   episode_index=eid, start_frame=start, instruction=prompt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="Pinned lerobot_v30 release root")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--count", type=int, default=1024)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--files", type=Path, help="Pinned release file metadata with blobId/LFS checksums")
    args = p.parse_args()
    if args.files:
        import hashlib
        files = json.loads(args.files.read_text())
        for entry in files:
            rel = Path(entry["rfilename"]).relative_to("lerobot_v30")
            if ".." in rel.parts:
                raise ValueError("Untrusted file path")
            src = args.root / rel
            if src.stat().st_size != entry["size"]:
                raise ValueError(f"Size mismatch for {rel}")
            if "lfs" in entry:
                valid = digest(src) == entry["lfs"]["sha256"]
            else:
                blob = b"blob %d\0" % entry["size"] + src.read_bytes()
                valid = hashlib.sha1(blob).hexdigest() == entry["blobId"]
            if not valid:
                raise ValueError(f"Checksum failure for {rel}")
        print("Verified", len(files), "source files", flush=True)
    sets = {s: load_suite(args.root / f"libero_{s}_no_noops_lerobot") for s in SUITES}
    groups = {(s,t): eps for s, (_,_,g,_) in sets.items() for t,eps in g.items()}
    if len(groups) != 40 or not 40 <= args.count <= sum(map(len,groups.values())):
        raise ValueError("Require four complete task suites and enough valid episodes")
    plan = schedule(groups, args.count, args.seed)
    args.output.mkdir(exist_ok=False, parents=True)
    jobs = [(i, entry, sets[entry[0][0]], args.output) for i,entry in enumerate(plan)]
    jobs.sort(key=lambda j: (j[1][0][0], j[1][1]["episode_index"]))
    samples = [None] * len(plan)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for n, (i, item) in enumerate(pool.map(window, jobs), 1):
            samples[i] = item
            if n % 32 == 0:
                print("decoded", n, flush=True)
    manifest = dict(native_source=dict(repo=REPO, revision=REVISION, seed=args.seed,
                    episodes={s: d[1]["total_episodes"] for s,d in sets.items()}),
                    trajectory_samples=samples, localization_samples=[])
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("READY", len(samples), "distinct episodes,",len(groups),"tasks")


if __name__ == "__main__":
    main()
