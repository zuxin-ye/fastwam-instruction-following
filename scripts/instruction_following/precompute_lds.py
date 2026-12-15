"""Cache frozen VAE/text features for native and LDS runs.

No trainable backbone features are cached. Source labels and sample identities
remain in the raw manifest; this file only normalizes and encodes them.
"""
import argparse
import gc
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize(values, stats):
    lower = torch.tensor(stats["global_min"], dtype=torch.float32)
    upper = torch.tensor(stats["global_max"], dtype=torch.float32)
    width = upper - lower
    constant = width < 1e-4
    width[constant] = 2.0
    scale = 2.0 / width
    offset = -1.0 - lower * scale
    offset[constant] = -lower[constant]
    return (torch.as_tensor(values, dtype=torch.float32) * scale + offset).clamp(-5, 5)


def grounding_labels(target_mask, other_mask, token_grid):
    """Pool original pixel masks directly onto four subcells per axis per token."""
    grid_shape = tuple(side * 4 for side in token_grid)
    target = torch.tensor(target_mask, dtype=torch.float32)[None, None]
    other = torch.tensor(other_mask, dtype=torch.float32)[None, None]
    if target.shape != other.shape or target.ndim != 4 or target.shape[-1] % 2:
        raise ValueError("Expected aligned two-camera instance masks")
    if ((target + other)[..., target.shape[-1] // 2:] != 0).any() or (target * other).any():
        raise ValueError("Candidate masks must be disjoint and exclude the wrist camera")
    if not all(((mask == 0) | (mask == 1)).all() for mask in (target, other)):
        raise ValueError("Segmentation masks must be binary 0/1")
    target_grid = F.adaptive_avg_pool2d(target, grid_shape)
    other_grid = F.adaptive_avg_pool2d(other, grid_shape)
    camera = torch.zeros_like(target_grid)
    camera[:, :, :, :grid_shape[1] // 2] = 1
    background = (camera - target_grid - other_grid).clamp_min(0)
    if target_grid.sum() <= 0 or other_grid.sum() <= 0:
        raise ValueError("Both target and competing objects must be visible")
    wt = 0.50 * target_grid / target_grid.sum()
    wo = 0.45 * other_grid / other_grid.sum()
    wb = 0.05 * background / background.sum().clamp_min(1e-8)
    weight = wt + wo + wb
    return {"grounding_target": (wt / weight.clamp_min(1e-8))[:, 0],
            "grounding_weight": weight[:, 0], "grounding_valid": weight[:, 0] > 0}


def training_pairs(cf):
    """Validate scene assignment and swap labels before mixing paired queries."""
    manifest = json.loads(cf.read_text())
    panel_path = cf.parent / "panel.json"
    if manifest["metadata"]["panel_sha256"] != sha256(panel_path):
        raise ValueError("Localization panel changed")
    panel = json.loads(panel_path.read_text())
    pairs = {}
    for row in manifest["localization_samples"]:
        if (panel["scene_split"][row["scene_id"]] != "train"
                or row["init_state_index"] < 10 or row["has_action_labels"]):
            raise ValueError("Reserved state, held-out scene, or action labels in CF training")
        pairs.setdefault(row["pair_id"], []).append(row)
    if not pairs:
        raise ValueError("Empty localization training panel")
    for pair in pairs.values():
        if len(pair) != 2 or pair[0]["prompt"] == pair[1]["prompt"]:
            raise ValueError("Need two distinct instructions per view")
        with np.load(cf.parent / pair[0]["path"]) as a, np.load(cf.parent / pair[1]["path"]) as b:
            for entry, data in zip(pair, (a, b)):
                if (str(data["prompt"].item()) != entry["prompt"] or
                        data["video"].shape != (1, 224, 448, 3) or "action_raw" in data):
                    raise ValueError("Expected first-frame-only localization input")
            if not (np.array_equal(a["video"], b["video"]) and
                    np.array_equal(a["target_mask"], b["other_mask"]) and
                    np.array_equal(a["other_mask"], b["target_mask"])):
                raise ValueError("CF observations must match with swapped masks")
    order = list(pairs.values())
    random.Random(42).shuffle(order)
    return [row for pair in order for row in pair]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cf-manifest", type=Path, help="Separate paired CF training manifest")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    import os
    os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(args.asset_root)
    os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true"
    from fastwam.models.wan22.helpers.loader import _load_registered_model
    from fastwam.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer

    raw = json.loads(args.manifest.read_text())
    stats = json.loads(args.stats.read_text())
    if args.cf_manifest:
        raw["localization_samples"] = training_pairs(args.cf_manifest)
    sources = []
    for kind in ("trajectory_samples", "localization_samples"):
        for index, item in enumerate(raw[kind]):
            source = args.cf_manifest if kind == "localization_samples" and args.cf_manifest else args.manifest
            path = source.parent / item["path"]
            if item.get("sha256") and sha256(path) != item["sha256"]:
                raise ValueError(f"Source hash mismatch: {path}")
            with np.load(path, allow_pickle=False) as archive:
                prompt = str(archive["prompt"].item())
            formatted = "A video recorded from a robot's point of view executing the following instruction: " + prompt
            sources.append((kind, index, item, path, formatted))
    # Encode each distinct instruction once; unload the frozen text model next.
    text_path = args.asset_root / "DiffSynth-Studio/Wan-Series-Converted-Safetensors/models_t5_umt5-xxl-enc-bf16.safetensors"
    tokenizer_path = args.asset_root / "Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl"
    encoder = _load_registered_model(str(text_path), "wan_video_text_encoder", torch.bfloat16, "cuda").eval().requires_grad_(False)
    tokenizer = HuggingfaceTokenizer(name=str(tokenizer_path), seq_len=128, clean="whitespace")
    contexts = {}
    with torch.no_grad():
        for prompt in dict.fromkeys(row[4] for row in sources):
            ids, mask = tokenizer([prompt], return_mask=True, add_special_tokens=True)
            mask = mask.to("cuda", dtype=torch.bool)
            context = encoder(ids.to("cuda"), mask)
            context = context * mask.unsqueeze(-1)
            # Match FastWAM.encode_prompt: zero padded text states, then expose
            # their positions through an all-ones attention mask.
            contexts[prompt] = (context.cpu(), torch.ones_like(mask).cpu())
    del encoder, tokenizer, context, ids, mask
    gc.collect()
    torch.cuda.empty_cache()
    vae_path = args.asset_root / "DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors"
    vae = _load_registered_model(str(vae_path), "wan_video_vae", torch.bfloat16, "cuda").eval().requires_grad_(False)
    result = {"trajectory_samples": [], "localization_samples": [], "base_checkpoint_sha256": sha256(args.base_checkpoint),
              "metadata": {"head_subcells": 4, "raw_manifest_sha256": sha256(args.manifest), "stats_sha256": sha256(args.stats),
                           "vae_sha256": sha256(vae_path), "text_sha256": sha256(text_path),
                           "scope": "controlled comparison" if args.cf_manifest else "feasibility",
                           "cf_manifest_sha256": sha256(args.cf_manifest) if args.cf_manifest else None,
                           "cf_manifest": str(args.cf_manifest) if args.cf_manifest else None,
                           "raw_manifest": str(args.manifest), "video_stride": 4, "cameras": "main left, wrist right"}}
    with torch.no_grad():
        for kind, index, item, path, prompt in sources:
            keys = (("video", "action_raw", "proprio_raw") if kind == "trajectory_samples"
                    else ("video", "state_raw", "target_mask", "other_mask"))
            with np.load(path, allow_pickle=False) as archive:
                data = {key: archive[key] for key in keys}
            video = data["video"]
            if kind == "trajectory_samples":
                if len(video) == 33:
                    video = video[::4]
                if len(video) != 9:
                    raise ValueError("Expected 9 video frames for the 32-action native horizon")
            if video.dtype != np.uint8 or video.shape[1:] != (224, 448, 3):
                raise ValueError(f"Unexpected RGB layout: {video.shape}, {video.dtype}")
            tensor = torch.from_numpy(video.copy()).permute(3, 0, 1, 2).unsqueeze(0).float()
            tensor = (tensor * (2.0 / 255.0) - 1.0).to("cuda", torch.bfloat16)
            # Eager frozen VAE avoids creating compiled training graphs.
            latent = vae.model.encode(tensor, vae.scale).detach().cpu()
            expected_frames = 3 if kind == "trajectory_samples" else 1
            if tuple(latent.shape) != (1, 48, expected_frames, 14, 28) or not torch.isfinite(latent).all():
                raise ValueError(f"Unexpected VAE output for {path}: {latent.shape}")
            sample = {"input_latents": latent, "context": contexts[prompt][0], "context_mask": contexts[prompt][1]}
            state = data.get("proprio_raw", data.get("state_raw"))
            if state is None:
                raise ValueError("Missing real proprioception")
            state = np.asarray(state).reshape(-1, 8)[0:1]
            sample["proprio"] = normalize(state, stats["state"]["default"]).unsqueeze(0)
            if kind == "trajectory_samples":
                actions = np.asarray(data["action_raw"])
                if actions.shape != (32, 7):
                    raise ValueError(f"Unexpected action horizon: {actions.shape}")
                sample["action"] = normalize(actions, stats["action"]["default"]).unsqueeze(0)
            else:
                sample.update(grounding_labels(data["target_mask"], data["other_mask"],
                                               (latent.shape[-2] // 2, latent.shape[-1] // 2)))
            name = f"{kind}_{index:03d}.pt"
            torch.save(sample, args.output / name)
            result[kind].append({"path": name, "sha256": sha256(args.output / name), "source": item,
                                 "prompt": prompt, "latent_shape": list(latent.shape)})
            print(json.dumps({"encoded": name, "latent": list(latent.shape)}), flush=True)
    (args.output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print("PRECOMPUTE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
