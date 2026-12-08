#!/usr/bin/env python3
"""Prepare a small, traceable LDS feasibility set from real LIBERO sources.

This is development data, not a held-out evaluation. Native trajectories come
from the original FastWAM release; simulator localization queries have no action
or future-video ground truth. Heavy assets remain outside Git.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request

REPO = "yuanty/LIBERO-fastwam"
SUITE = "lerobot_v30/libero_object_no_noops_lerobot"
PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"
NATIVE_FILES = (
    "meta/info.json", "meta/stats.json", "meta/tasks.parquet",
    "meta/episodes/chunk-000/file-000.parquet",
    "data/chunk-000/file-000.parquet",
    "videos/observation.images.image/chunk-000/file-000.mp4",
    "videos/observation.images.wrist_image/chunk-000/file-000.mp4",
)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    partial = path.with_suffix(path.suffix + ".part")
    deadline = time.monotonic() + 600
    for attempt in range(4):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"User-Agent": "FastWAM-LDS-feasibility"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=90) as src:
                if offset and src.status != 206:
                    raise ValueError("Server did not honor resume; retaining partial rather than restarting")
                with partial.open("ab" if offset else "wb") as dst:
                    while block := src.read(1 << 20):
                        dst.write(block)
                        if time.monotonic() > deadline:
                            raise TimeoutError("10-minute download budget exhausted; partial retained")
            partial.replace(path)
            break
        except (OSError, TimeoutError) as error:
            print("DOWNLOAD_PAUSED", path.name, str(error), flush=True)
            if attempt == 3 or time.monotonic() > deadline:
                raise
            time.sleep(1)
    print("DOWNLOADED", path.name, path.stat().st_size, flush=True)


def read_video_frames(path, timestamps, fps):
    """Read nearest frames by presentation time; validate all requested frames."""
    import av
    import numpy as np
    requested = np.asarray(timestamps, dtype=float)
    frames = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        container.seek(max(0, int((requested[0] - 0.15) / float(stream.time_base))), stream=stream)
        for frame in container.decode(stream):
            timestamp = float(frame.pts * frame.time_base)
            if len(frames) < len(requested) and timestamp >= requested[len(frames)] - 0.5 / fps:
                if abs(timestamp - requested[len(frames)]) > 0.6 / fps:
                    raise ValueError(f"Video alignment failure: {timestamp} vs {requested[len(frames)]}")
                frames.append(frame.to_ndarray(format="rgb24"))
            if len(frames) == len(requested):
                break
    if len(frames) != len(requested):
        raise ValueError(f"Video ended with {len(frames)}/{len(requested)} frames")
    return frames


def join_cameras(left, right):
    """Match native FastWAM: resize each camera to 224², concatenate horizontally."""
    import numpy as np
    from PIL import Image
    def resize(x):
        return np.asarray(Image.fromarray(x).resize((224, 224), Image.Resampling.BILINEAR))
    return np.concatenate([resize(left), resize(right)], axis=1)


def instance_masks(segmentation, instance_map, target, candidates):
    """Return instruction-specific masks; no labels ever extend into the wrist view."""
    import numpy as np
    if segmentation.shape != (224,224):
        raise ValueError("Expected already oriented 224x224 main-camera segmentation")
    if target not in candidates or target not in instance_map:
        raise ValueError("Target must have an explicit candidate-to-instance mapping")
    target_mask = np.zeros((224,448),dtype=bool)
    other_mask = np.zeros_like(target_mask)
    target_mask[:,:224] = segmentation == instance_map[target]
    if not target_mask.any():
        raise ValueError("Target is not visible in this observed view")
    other_ids = [instance_map[n] for n in candidates if n != target and n in instance_map]
    other_mask[:,:224] = np.isin(segmentation,other_ids)
    return target_mask, other_mask, target_mask | other_mask


def segmentation_color_ids(rgb):
    """Decode MuJoCo ID colors safely under NumPy 2 scalar-promotion rules."""
    import numpy as np
    colors=np.asarray(rgb,dtype=np.int32)
    return colors[:,:,0]+colors[:,:,1]*256+colors[:,:,2]*65536


def numpy2_segmentation_compat():
    """Process-local fix for old robosuite's uint8 * 256 segmentation decode.

    Preserve its renderer and geom/object mapping; only promote arithmetic.
    No installed files are patched and RGB-only rendering keeps its original path.
    """
    import numpy as np
    from robosuite.utils.binding_utils import MjRenderContext
    original=MjRenderContext.read_pixels
    def read_pixels(self,width,height,depth=False,segmentation=False):
        if not segmentation:
            return original(self,width,height,depth=depth,segmentation=False)
        pixels=original(self,width,height,depth=depth,segmentation=False)
        rgb,z=pixels if depth else (pixels,None)
        indices=segmentation_color_ids(rgb)
        indices[indices >= self.scn.ngeom+1]=0
        ids=np.full((self.scn.ngeom+1,2),-1,dtype=np.int32)
        for i in range(self.scn.ngeom):
            geom=self.scn.geoms[i]
            if geom.segid != -1:
                ids[geom.segid+1]=[geom.objtype,geom.objid]
        result=ids[indices]
        return (result,z) if depth else result
    MjRenderContext.read_pixels=read_pixels


def native(args):
    import numpy as np
    import pyarrow.parquet as pq
    root = Path(args.output)
    raw = root / "sources" / "LIBERO-fastwam"
    root.mkdir(parents=True, exist_ok=True)
    revision = args.revision
    if not revision:
        with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{REPO}", timeout=30) as f:
            revision = json.load(f)["sha"]
    identity = {"repo": REPO, "revision": revision, "suite": SUITE}
    for name in NATIVE_FILES:
        if args.video_prefixes and name.endswith(".mp4"):
            prefix = (raw / name).with_name("file-000.prefix.mp4")
            if not prefix.exists():
                raise FileNotFoundError(f"Explicit verified-download prefix required: {prefix}")
            continue
        download(f"https://huggingface.co/datasets/{REPO}/resolve/{revision}/{SUITE}/{name}", raw / name)
    info = json.loads((raw / "meta/info.json").read_text())
    episodes = pq.read_table(raw / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
    rows = pq.read_table(raw / "data/chunk-000/file-000.parquet").to_pylist()
    tasks = pq.read_table(raw / "meta/tasks.parquet").to_pylist()
    print("EPISODE_KEYS", sorted(episodes[0]), "TASK_ROWS", tasks[:2], flush=True)
    task_lookup = {int(t.get("task_index", i)): t.get("task", t.get("__index_level_0__")) for i, t in enumerate(tasks)}
    manifest = {"schema": "fastwam_lds_feasibility_v1", "split": "development_feasibility_only", "native_source": identity,
                "native": [], "queries": [], "notes": "No held-out/generalization claim. Raw action/state require released-checkpoint normalization before model input."}
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        manifest["queries"] = json.loads(manifest_path.read_text()).get("queries", [])
    cams = ["observation.images.image", "observation.images.wrist_image"]
    for ep in episodes:
        if len(manifest["native"]) >= args.episodes:
            break
        if any(int(ep[f"videos/{cam}/file_index"]) != 0 or int(ep[f"videos/{cam}/chunk_index"]) != 0 for cam in cams):
            continue
        episode_id = int(ep["episode_index"])
        ep_rows = [v for v in rows if int(v["episode_index"]) == episode_id]
        ep_rows.sort(key=lambda v: int(v["frame_index"]))
        if len(ep_rows) < 33:
            continue
        task_index = int(ep_rows[0]["task_index"])
        instruction = task_lookup[task_index]
        if not instruction:
            raise ValueError("Task text missing from official metadata")
        arrays = []
        for cam in cams:
            t0 = float(ep[f"videos/{cam}/from_timestamp"])
            video_path = raw / f"videos/{cam}/chunk-000/file-000.mp4"
            if args.video_prefixes:
                video_path = video_path.with_name("file-000.prefix.mp4")
            arrays.append(read_video_frames(video_path, t0 + np.arange(33)/info["fps"], info["fps"]))
        video_full = np.stack([join_cameras(a,b) for a,b in zip(*arrays)])
        action = np.asarray([v["action"] for v in ep_rows[:32]], dtype=np.float32)
        state = np.asarray([v["observation.state"] for v in ep_rows[:32]], dtype=np.float32)
        name = f"trajectories/episode_{episode_id:06d}_f000000.npz"
        path = root/name; path.parent.mkdir(exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        np.savez_compressed(path, video_full=video_full, video=video_full[::4], action_raw=action,
                            proprio_raw=state, source_frame_indices=np.arange(33), prompt=instruction)
        manifest["native"].append({"path":name,"sha256":digest(path),"episode_index":episode_id,
                                  "task_index":task_index,"instruction":instruction,"start_frame":0,
                                  "action_frames":32,"video_frames":9,"video_stride":4,"source_frames":33})
        print("NATIVE_PREPARED", name, instruction, flush=True)
    if len(manifest["native"]) < args.episodes:
        raise ValueError("Insufficient matching dual-camera episodes in first video shard")
    manifest["native_source"]["files"] = {}
    for name in NATIVE_FILES:
        path = raw/name
        prefix = args.video_prefixes and name.endswith(".mp4")
        if prefix:
            path = path.with_name("file-000.prefix.mp4")
        manifest["native_source"]["files"][name] = {
            "downloaded_path":str(path.relative_to(root)), "sha256":digest(path),
            "bytes":path.stat().st_size, "complete_source_file":not prefix,
            "byte_range":([0,path.stat().st_size-1] if prefix else None),
            "entire_source_sha256_verified":not prefix}
    manifest["trajectory_samples"] = manifest["native"]
    manifest["localization_samples"] = manifest["queries"]
    manifest_path.write_text(json.dumps(manifest, indent=2)+"\n")
    print("MANIFEST", manifest_path, flush=True)


def queries(args):
    """Render true instance masks for paired instructions on one observed scene."""
    import importlib.metadata
    import numpy as np
    from PIL import Image, ImageDraw
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.transform_utils import quat2axisangle
    numpy2_segmentation_compat()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        "schema":"fastwam_lds_feasibility_v1", "split":"development_feasibility_only", "native":[], "queries":[]}
    if manifest.get("queries"):
        raise FileExistsError("Localization query records already exist; refusing to overwrite")
    suite = benchmark.get_benchmark_dict()["libero_object"]()
    task = suite.get_task(0)
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=224, camera_widths=224,
                            camera_segmentations="instance")
    try:
        env.seed(42)
        env.reset()
        initial = suite.get_task_init_states(0)[0]
        obs = env.set_init_state(initial)
        for _ in range(30):
            obs, _, _, _ = env.step([0,0,0,0,0,0,-1])
        # Exactly the existing LIBERO inference orientation, applied to RGB and labels alike.
        rgb = join_cameras(np.ascontiguousarray(obs["agentview_image"][::-1,::-1]),
                           np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1,::-1]))
        seg = np.asarray(obs["agentview_segmentation_instance"])[::-1,::-1].squeeze(-1)
        instance_map = {str(name): index+1 for index,name in enumerate(env.env.model.instances_to_ids.keys())}
        print("INSTANCE_MAP", instance_map, "VISIBLE_IDS", np.unique(seg).tolist(), flush=True)
        object_names = [name for name in env.env.objects_dict if name != "basket_1"]
        target_names = ["alphabet_soup_1", "salad_dressing_1"]
        for name in target_names:
            if name not in instance_map or not np.any(seg == instance_map[name]):
                raise ValueError(f"Required candidate not visible: {name}")
        state = np.concatenate([obs["robot0_eef_pos"],quat2axisangle(obs["robot0_eef_quat"]),obs["robot0_gripper_qpos"]]).astype(np.float32)
        scene = {"benchmark":"libero_object", "task_id":0, "task_name":task.name,
                 "init_state_index":0, "init_state_sha256":hashlib.sha256(np.asarray(initial).tobytes()).hexdigest(),
                 "seed":42, "settle_steps":30, "bddl_sha256":digest(bddl),
                 "instance_ids":instance_map, "candidate_objects":object_names,
                 "orientation":"RGB and segmentation both reversed on height and width, matching existing eval_libero_single input",
                 "mujoco":importlib.metadata.version("mujoco"),
                 "segmentation_compatibility":"Process-local robosuite read_pixels int32 ID-color arithmetic for NumPy 2; installed package unchanged",
                 "supervision":"simulator instance segmentation, localization only; no action or future-video targets"}
        (root/"queries").mkdir(exist_ok=True)
        for target in target_names:
            mask, other, valid = instance_masks(seg,instance_map,target,object_names)
            camera_mask = np.zeros_like(mask); camera_mask[:,:224] = True
            ys,xs = np.nonzero(mask)
            bbox = [int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]
            instruction = f"pick up the {target.rsplit('_',1)[0].replace('_',' ')} and place it in the basket"
            name = f"queries/object_init0_{target}.npz"
            path = root/name
            if path.exists():
                raise FileExistsError(path)
            np.savez_compressed(path, video=rgb[None], image=rgb, state_raw=state,
                                target_mask=mask, other_mask=other, main_valid=valid,
                                main_camera_mask=camera_mask, target_bbox=np.asarray(bbox),
                                prompt=instruction)
            overlay = rgb.astype(float)
            overlay[mask] = .55*overlay[mask]+.45*np.asarray([0,255,0])
            overlay[other] = .65*overlay[other]+.35*np.asarray([255,50,50])
            overlay = Image.fromarray(overlay.astype(np.uint8))
            d=ImageDraw.Draw(overlay);d.rectangle(bbox,outline="lime",width=2)
            d.text((3,3),target,fill="white",stroke_width=1,stroke_fill="black")
            overlay_path = path.with_suffix(".png");overlay.save(overlay_path)
            record = {"path":name,"sha256":digest(path),"scene_id":"libero_object_task0_init0_seed42_settle30",
                      "instruction":instruction,"target_object":target,"target_instance_id":instance_map[target],
                      "target_pixels":int(mask.sum()),"other_pixels":int(other.sum()),"bbox_xyxy":bbox,
                      "overlay":str(overlay_path.relative_to(root)),"has_action_labels":False}
            manifest["queries"].append(record)
            print("QUERY_PREPARED", record,flush=True)
        (root/"queries/scene.json").write_text(json.dumps(scene,indent=2)+"\n")
        manifest["query_source"]={"path":"queries/scene.json","sha256":digest(root/"queries/scene.json")}
        manifest["mask_contract"]={"main_valid":"union of target and other candidate masks; excludes wrist camera and background",
                                   "main_camera_mask":"all left-camera cells, including background, for explicitly weighted background loss"}
        manifest["trajectory_samples"] = manifest["native"]
        manifest["localization_samples"] = manifest["queries"]
        manifest_path.write_text(json.dumps(manifest,indent=2)+"\n")
    finally:
        env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--revision")
    p.add_argument("--episodes",type=int,default=4)
    p.add_argument("--video-prefixes",action="store_true",help="Use explicit faststart MP4 prefixes; record partial-source provenance and require every selected frame to decode")
    p.add_argument("--mode",choices=["native","queries"],default="native")
    args=p.parse_args()
    (native if args.mode == "native" else queries)(args)


if __name__ == "__main__":
    main()
