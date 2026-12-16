"""Exclusive task claims for shared-storage CF evaluation, with per-episode commits."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import socket
import time

from evaluate_cf import ROOT, SUITES, atomic, digest


def read(path):
    return json.loads(Path(path).read_text())


def stem(task, index):
    return f"task_{task:02d}_init_{index:02d}"


def protocol(suite):
    return dict(seed=42, settle=30, replan=10,
                max_steps={"object":280, "spatial":220, "long":500, "ood":220}[suite])


def check_episode(root, suite, task, index, role):
    key = stem(task, index)
    path = root / "trajectories" / (key + ".json")
    row = read(path)
    video = root / "videos" / (key + ".mp4")
    expected = {"suite":"libero_cf_"+suite, "task_id_1based":task,
                "episode_index":index, "status":"COMPLETE", "protocol":protocol(suite),
                "task_description":role["instruction"], "video":"videos/"+video.name}
    if any(row.get(k) != v for k,v in expected.items()) or not row.get("steps"):
        raise ValueError(f"Incomplete or mismatched episode {path}")
    if not video.stat().st_size or digest(video) != row["video_sha256"]:
        raise ValueError(f"Video verification failed {video}")
    if not row.get("initial_state_sha256") or not row.get("bddl_sha256"):
        raise ValueError(f"Missing scene identity {path}")
    return row


def publish(source, target, suite, task, index, role):
    """No replace. JSON appears last so readers cannot see an unfinished episode."""
    row = check_episode(source, suite, task, index, role)
    key = stem(task, index)
    os.link(source / row["video"], target / row["video"])
    rel = Path("trajectories") / (key+".json")
    os.link(source / rel, target / rel)
    return row


def prepare(original, queue, expected):
    from evaluate_cf_worker import load_roles
    roles = ROOT / "results/libero_cf_baseline/per_task_metrics.csv"
    plan = {"original":str(original.resolve()), "created":time.time(), "arms":{}}
    merged = queue / "merged"
    merged.mkdir(parents=True, exist_ok=False)
    (queue / "claims").mkdir()
    for arm in "BC":
        origin = original / (arm+"-1024")
        dest = merged / origin.name
        dest.mkdir()
        identity = read(origin / "identity.json")
        if (identity["step"] != 1024 or identity["initial_state_indices"] != list(range(10))
                or identity["roles_sha256"] != digest(roles)
                or digest(identity["checkpoint"]) != identity["checkpoint_sha256"]
                or (identity["seed"],identity["settle"],identity["replan"]) != (42,30,10)):
            raise ValueError("Invalid original evaluation identity")
        old_hash = digest(origin / "identity.json")
        identity["resume_source_sha256"] = old_hash
        identity["resume_note"] = "Original identity describes A40 episodes. See resume fields on new episodes for device and worker."
        atomic(dest / "identity.json", identity)
        entry = {"original_sha256":old_hash, "missing":{}, "retained":0}
        plan["arms"][arm] = entry
        for suite, count in SUITES.items():
            role_map = load_roles(roles, suite)
            source = origin / suite
            target = dest / suite
            for subdir in ("trajectories","videos"):
                (target / subdir).mkdir(parents=True)
            pending = {}
            keys = set()
            for task in range(1, count+1):
                for i in range(10):
                    key = stem(task,i)
                    if not (source/"trajectories"/(key+".json")).exists():
                        pending.setdefault(str(task),[]).append(i)
                        continue
                    publish(source,target,suite,task,i,role_map[task-1])
                    keys.add(key)
            for subdir, ext in (("trajectories","json"),("videos","mp4")):
                if {p.stem for p in (source/subdir).glob("*."+ext)} != keys:
                    raise ValueError("Unexpected historical files in "+str(source))
            if suite=="object" and pending:
                raise ValueError("Object must already be complete")
            entry["missing"][suite] = pending
            entry["retained"] += len(keys)
    got = [plan["arms"][a]["retained"] for a in "BC"]
    if got != list(expected):
        raise ValueError(f"Historical counts changed {got}")
    atomic(queue / "plan.json", plan)
    print("retained",got,"missing",1000-sum(got))


def lane_info(a):
    launch = read(a.output.parent/"launch.json")
    ready = read(a.output.parent/"server_ready.json")
    ident = read(a.queue/"merged"/(a.arm+"-1024")/"identity.json")
    plan = read(a.queue/"plan.json")["arms"][a.arm]
    if (a.trials != 10 or launch["arm"] != a.arm or launch["host"] != socket.gethostname()
            or launch["original_identity"] != plan["original_sha256"]
            or ident["resume_source_sha256"] != launch["original_identity"]
            or digest(a.roles) != ident["roles_sha256"]
            or digest(a.work/"VLA-CF/eval/main_cf.py") != ident["implementation_sha256"]["main_cf.py"]
            or launch["port"] != a.port or ready["port"] != a.port
            or ready["base_sha256"] != ident["base_checkpoint_sha256"]
            or ready["checkpoint_sha256"] != ident["checkpoint_sha256"]
            or launch["checkpoint_sha256"] != ident["checkpoint_sha256"]):
        raise ValueError("Worker/server or data identity mismatch")
    os.kill(ready["pid"], 0)
    return plan["missing"][a.suite], dict(launch, lane=a.output.parent.name, worker=a.slot,
        pid=os.getpid(), worker_commit=(a.output.parent/"worker.commit").read_text().strip(),
        worker_sha256=digest(Path(__file__).with_name("evaluate_cf_worker.py")))


def claim(queue, arm, suite, task, pending, info):
    """One shared directory per arm/suite/task. Never steal a stale claim."""
    target = queue / "merged" / (arm+"-1024") / suite
    lock = queue / "claims" / f"{arm}-{suite}-{task:02d}"
    if not pending:
        return []
    try:
        lock.mkdir()
    except FileExistsError:
        return []
    remaining = [i for i in pending if not (target/"trajectories"/(stem(task,i)+".json")).exists()]
    atomic(lock/"owner.json",dict(info, indices=remaining, time=time.time()))
    return remaining


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original",required=True,type=Path)
    p.add_argument("--queue",required=True,type=Path)
    p.add_argument("--expected",required=True,type=int,nargs=2)
    a=p.parse_args()
    prepare(a.original, a.queue, a.expected)
