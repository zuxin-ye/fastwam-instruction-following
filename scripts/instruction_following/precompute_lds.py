"""Cache frozen VAE/text features for the real-data LDS feasibility run.

No trainable backbone features are cached. Source labels and sample identities
remain in the raw manifest; this file only normalizes and encodes them.
"""
import argparse
import gc
import hashlib
import json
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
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
    sources = []
    for kind in ("trajectory_samples", "localization_samples"):
        for index, item in enumerate(raw[kind]):
            path = args.manifest.parent / item["path"]
            if item.get("sha256") and sha256(path) != item["sha256"]:
                raise ValueError(f"Source hash mismatch: {path}")
            with np.load(path, allow_pickle=False) as archive:
                data = {key: archive[key] for key in archive.files}
            prompt = str(data["prompt"].item())
            formatted = "A video recorded from a robot's point of view executing the following instruction: " + prompt
            sources.append((kind, index, item, data, formatted))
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
              "metadata": {"raw_manifest_sha256": sha256(args.manifest), "stats_sha256": sha256(args.stats),
                           "vae_sha256": sha256(vae_path), "text_sha256": sha256(text_path),
                           "scope": "small real-data development feasibility only; no efficacy or generalization claim",
                           "raw_manifest": str(args.manifest), "video_stride": 4, "cameras": "main left, wrist right"}}
    with torch.no_grad():
        for kind, index, item, data, prompt in sources:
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
                target = torch.tensor(data["target_mask"], dtype=torch.float32)[None, None]
                other = torch.tensor(data["other_mask"], dtype=torch.float32)[None, None]
                if target.max() > 1 or other.max() > 1:
                    raise ValueError("Segmentation masks must be binary 0/1")
                target_grid = F.adaptive_avg_pool2d(target, (14, 28))
                other_grid = F.adaptive_avg_pool2d(other, (14, 28))
                camera = torch.zeros_like(target_grid)
                camera[:, :, :, :14] = 1
                background = (camera - target_grid - other_grid).clamp_min(0)
                if target_grid.sum() <= 0 or other_grid.sum() <= 0:
                    raise ValueError("Both target and competing objects must be visible")
                wt = 0.50 * target_grid / target_grid.sum()
                wo = 0.45 * other_grid / other_grid.sum()
                wb = 0.05 * background / background.sum().clamp_min(1e-8)
                weight = wt + wo + wb
                sample["grounding_target"] = (wt / weight.clamp_min(1e-8))[:, 0]
                sample["grounding_weight"] = weight[:, 0]
                sample["grounding_valid"] = (weight[:, 0] > 0)
                if not (sample["grounding_valid"] & (sample["grounding_target"] > 0)).any():
                    raise ValueError("Target absent from main-camera token grid")
            name = f"{kind}_{index:03d}.pt"
            torch.save(sample, args.output / name)
            result[kind].append({"path": name, "sha256": sha256(args.output / name), "source": item,
                                 "prompt": prompt, "latent_shape": list(latent.shape)})
            print(json.dumps({"encoded": name, "latent": list(latent.shape)}), flush=True)
    (args.output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print("PRECOMPUTE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
