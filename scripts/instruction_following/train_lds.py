#!/usr/bin/env python3
"""Bounded single-GPU LDS training; never count microbatches as updates.

Manifest paths are relative to the manifest. Each trajectory/localization entry
has ``path`` and ``sha256``; PT files contain pre-encoded tensor dictionaries.
Only trusted locally prepared PT/base/checkpoint files should be supplied.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(path, require_localization=True):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text())
    for role in ("trajectory_samples", "localization_samples"):
        entries = manifest.get(role)
        if role == "localization_samples" and not require_localization and not entries:
            manifest[role] = []
            continue
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"{role} must contain at least one real sample")
        for entry in entries:
            if not isinstance(entry, dict) or not entry.get("path") or not entry.get("sha256"):
                raise ValueError(f"Each {role} entry requires path and sha256")
            source = (path.parent / entry["path"]).resolve()
            if not source.is_file() or sha256_file(source) != entry["sha256"]:
                raise ValueError(f"Missing or changed sample: {source}")
            entry["resolved_path"] = str(source)
    return manifest, sha256_file(path)


def random_stream_seed(seed, role, index):
    """Same native sample index has the same noise regardless of localization calls."""
    if role not in ("native", "localization") or index < 0:
        raise ValueError("Unknown random stream or invalid sample index")
    return int.from_bytes(hashlib.sha256(f"lds-stream-v1:{seed}:{role}:{index}".encode()).digest()[:8], "big") % (2 ** 63)


def allocate_attempt(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for index in range(1, 10000):
        attempt = output / f"attempt_{index:03d}"
        try:
            attempt.mkdir()
            return attempt
        except FileExistsError:
            continue
    raise RuntimeError("Too many attempts")


def atomic_json(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    with temporary.open("x") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def validate_resume(payload, identity, config):
    if payload.get("schema_version") not in (1, 2):
        raise ValueError("Unsupported checkpoint schema")
    if payload.get("identity") != identity:
        raise ValueError("Resume data/base-checkpoint identity differs")
    saved_config = payload.get("training_config")
    if saved_config != config:
        # Historical coarse 50-update states require an explicit legacy mode.
        # Never silently reinterpret them as fine-head or isolated-stream runs.
        legacy_compatible = (payload.get("schema_version") == 1 and
                             config.get("head_subcells") == 1 and
                             config.get("random_stream") == "legacy" and
                             saved_config == {k: v for k, v in config.items()
                                              if k not in {"head_subcells", "random_stream", "sample_order"}})
        if not legacy_compatible:
            raise ValueError("Resume training configuration differs")
    if not isinstance(payload.get("next_step"), int) or payload["next_step"] < 0:
        raise ValueError("Invalid next_step")
    for key in ("trainable_state", "optimizer", "scheduler", "rng", "probe"):
        if key not in payload:
            raise ValueError(f"Incomplete training state: {key}")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--base-checkpoint", required=True, type=Path)
    p.add_argument("--steps", type=int, default=50, help="Total logical optimizer updates, including resumed updates")
    p.add_argument("--stop-after", type=int, help="Maximum additional updates in this attempt")
    p.add_argument("--resume", type=Path)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--layers", default="9,19,29")
    p.add_argument("--lambda-localization", type=float, default=0.25)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--gradient-accumulation", type=int, default=1)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--save-every", type=int, default=64)
    p.add_argument("--milestones", default="128,512,1024")
    p.add_argument("--head-subcells", type=int, choices=(1,4), default=4)
    p.add_argument("--random-stream", choices=("per_update_v1", "legacy"), default="per_update_v1")
    p.add_argument("--warmup-steps", type=int, default=2)
    p.add_argument("--max-wall-time", type=float, default=7200)
    p.add_argument("--seed", type=int, default=42)
    return p


def run(args):
    if min(args.steps, args.rank, args.gradient_accumulation, args.save_every) <= 0:
        raise ValueError("Step counts, rank and accumulation must be positive")
    if args.stop_after is not None and args.stop_after <= 0:
        raise ValueError("stop-after must be positive")
    if args.max_wall_time <= 0 or args.warmup_steps < 0:
        raise ValueError("Invalid wall-time or warmup bound")
    if not math.isfinite(args.lambda_localization) or args.lambda_localization < 0:
        raise ValueError("Localization coefficient must be finite and nonnegative")
    localization_enabled = args.lambda_localization > 0
    manifest, manifest_hash = load_manifest(args.manifest, require_localization=localization_enabled)
    if localization_enabled and manifest.get("metadata", {}).get("head_subcells", 1) != args.head_subcells:
        raise ValueError("Manifest grounding label geometry does not match the head")
    milestones = {int(x) for x in args.milestones.split(",") if x.strip()}
    if any(x <= 0 for x in milestones):
        raise ValueError("Milestones must be positive optimizer steps")
    base_hash = sha256_file(args.base_checkpoint)
    if manifest.get("base_checkpoint_sha256") not in (None, base_hash):
        raise ValueError("Manifest base checkpoint hash differs")
    identity = {"manifest_sha256": manifest_hash, "base_checkpoint_sha256": base_hash}
    layers = [int(x) for x in args.layers.split(",")]
    config = {"rank": args.rank, "layers": layers, "lambda_localization": args.lambda_localization,
              "learning_rate": args.learning_rate, "weight_decay": args.weight_decay,
              "gradient_accumulation": args.gradient_accumulation, "max_grad_norm": args.max_grad_norm,
              "seed": args.seed, "dtype": "bf16_base_fp32_adapters", "scheduler": "constant",
              "head_subcells": args.head_subcells, "random_stream": args.random_stream,
              "sample_order": "manifest_cyclic_v1"}
    attempt = allocate_attempt(args.output)
    start = time.monotonic()
    log = (attempt / "updates.jsonl").open("x", buffering=1)
    torch = None
    global_step = 0
    durations = []
    historical_peak_allocated = 0
    historical_peak_reserved = 0
    previous_alarm = signal.getsignal(signal.SIGALRM)
    def timeout_handler(signum, frame):
        raise TimeoutError("Attempt wall-time budget exhausted")
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.setitimer(signal.ITIMER_REAL, args.max_wall_time)
    def emit(event, **fields):
        entry = {"time": datetime.now(timezone.utc).isoformat(), "event": event, **fields}
        log.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
        log.flush()
        os.fsync(log.fileno())
        print(json.dumps(entry, ensure_ascii=False, allow_nan=False), flush=True)
    def git(*command):
        return subprocess.run(["git", "-C", str(ROOT), *command], capture_output=True, text=True).stdout.strip()
    metadata = {"argv": sys.argv, "cwd": str(Path.cwd()), "identity": identity,
                "training_config": config, "commit": git("rev-parse", "HEAD"),
                "dirty": git("status", "--porcelain=v1"), "requested_total_steps": args.steps,
                "stop_after": args.stop_after, "max_wall_time": args.max_wall_time,
                "warmup_steps": args.warmup_steps, "resume": str(args.resume) if args.resume else None}
    atomic_json(attempt / "execution.json", metadata)
    try:
        import torch as _torch
        import numpy as np
        from omegaconf import OmegaConf
        from fastwam.runtime import create_fastwam
        torch = _torch
        if not torch.cuda.is_available():
            raise RuntimeError("This runner requires the authorized CUDA GPU")
        torch.cuda.reset_peak_memory_stats()
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        np.random.seed(args.seed)
        emit("environment", pid=os.getpid(), hostname=os.uname().nodename, python=sys.version,
             torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
             gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory)
        composed = OmegaConf.create({"model": OmegaConf.load(ROOT / "configs/model/fastwam.yaml"),
                                    "data": {"train": {"processor": {"proprio_output_dim": 8, "action_output_dim": 7}}}})
        composed.model.skip_dit_load_from_pretrain = True
        composed.model.action_dit_pretrained_path = None
        composed.model.load_text_encoder = False
        composed.model.compile_training_denoise = False
        model_kwargs = OmegaConf.to_container(composed.model, resolve=True)
        model_kwargs.pop("_target_", None)
        model_kwargs.update(device="cuda", model_dtype=torch.bfloat16)
        atomic_json(attempt / "resolved_model.json", {k: v for k, v in model_kwargs.items() if k != "model_dtype"})
        model = create_fastwam(**model_kwargs)
        # Published checkpoint is loaded strictly before LoRA changes the key set.
        base = torch.load(args.base_checkpoint, map_location="cpu", weights_only=False)
        if "mot" not in base:
            raise ValueError("Full FastWAM mot checkpoint required; video-only legacy weights are insufficient")
        result = model.mot.load_state_dict(base["mot"], strict=True)
        if model.proprio_encoder is not None:
            model.proprio_encoder.load_state_dict(base["proprio_encoder"], strict=True)
        del base
        emit("base_loaded", missing_keys=len(result.missing_keys), unexpected_keys=len(result.unexpected_keys))
        model.enable_lds(rank=args.rank, layers=layers, lambda_localization=args.lambda_localization,
                         checkpointing=True, camera="left", head_subcells=args.head_subcells)
        model.configure_lds_trainable()
        trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
        if not trainable or any("lora" not in n.lower() and "head" not in n.lower() for n in trainable):
            raise RuntimeError(f"Unexpected trainable parameter scope: {list(trainable)}")
        # FP32 master parameters avoid BF16 quantization swallowing small updates.
        for parameter in trainable.values():
            parameter.data = parameter.data.float()
        for module_name in ("vae", "text_encoder"):
            module = getattr(model, module_name, None)
            if module is not None:
                module.to("cpu")
        model.train()
        frozen = {name: (p, p._version) for name, p in model.named_parameters() if not p.requires_grad}
        lora = {n: p for n, p in trainable.items() if "lora" in n.lower()}
        if not lora:
            raise RuntimeError("No video LoRA trainables found")
        initial_hash = hashlib.sha256()
        for name, parameter in sorted(lora.items()):
            initial_hash.update(name.encode())
            initial_hash.update(parameter.detach().cpu().contiguous().numpy().tobytes())
        emit("initial_lora", sha256=initial_hash.hexdigest(), trainable_tensors=len(lora),
             grounding_head_count=len(model.grounding_heads), random_stream=args.random_stream,
             native_sample_count=len(manifest["trajectory_samples"]))
        optimizer = torch.optim.AdamW(list(trainable.values()), lr=args.learning_rate,
                                      weight_decay=args.weight_decay, betas=(0.9, 0.95))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        atomic_json(attempt / "trainable_parameters.json", {n: list(p.shape) for n, p in trainable.items()})

        def rng_state():
            return {"python": random.getstate(), "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}
        def restore_rng(state):
            random.setstate(state["python"])
            np.random.set_state(state["numpy"])
            torch.set_rng_state(state["torch"].cpu())
            torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])
        def sample_for(role, index):
            entries = manifest[role]
            sample = torch.load(entries[index % len(entries)]["resolved_path"], map_location="cpu", weights_only=False)
            if not isinstance(sample, dict):
                raise ValueError("Pre-encoded sample must be a dictionary")
            required = {"input_latents", "context", "context_mask", "proprio"}
            required |= {"action"} if role == "trajectory_samples" else {"grounding_target", "grounding_valid"}
            if not required.issubset(sample):
                raise ValueError(f"Missing {role} fields: {sorted(required - sample.keys())}")
            if role == "localization_samples" and "action" in sample:
                raise ValueError("Localization-only queries must not contain action ground truth")
            return {k: v.to("cuda", dtype=(torch.float32 if k in {"grounding_target", "grounding_weight"}
                                          else torch.bfloat16) if v.is_floating_point() else v.dtype)
                    if isinstance(v, torch.Tensor) else v for k, v in sample.items()}
        def losses_for(sample, localization=False, index=0):
            # Fork both CPU/CUDA states so extra C localization work never
            # advances the matched B/C native diffusion stream.
            with (torch.random.fork_rng(devices=[torch.cuda.current_device()]) if args.random_stream == "per_update_v1" else nullcontext()):
                if args.random_stream == "per_update_v1":
                    seed = random_stream_seed(args.seed, "localization" if localization else "native", index)
                    torch.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    value = model.localization_only(sample) if localization else model.training_loss(sample)
            loss, detail = value if isinstance(value, tuple) else (value, {})
            if not bool(torch.isfinite(loss).all()):
                raise FloatingPointError("Non-finite loss")
            return loss, detail
        def clear():
            model.clear_loss_tensors()
        def probe():
            saved = rng_state()
            try:
                with torch.no_grad():
                    original, detail = losses_for(sample_for("trajectory_samples", 0))
                    values = {"trajectory": float(original.item()), **{k: float(v) for k, v in detail.items()}}
                    clear()
                    if localization_enabled:
                        local, _ = losses_for(sample_for("localization_samples", 0), True)
                        values["localization"] = float(local.item())
                        clear()
                return {"rng": saved, "values": values}
            finally:
                restore_rng(saved)
        def check_frozen():
            changed = [n for n, (p, version) in frozen.items() if p.requires_grad or p.grad is not None or p._version != version]
            if changed:
                raise RuntimeError(f"Frozen parameters changed or accumulated gradients: {changed[:8]}")
        def checkpoint():
            state = {"schema_version": 2, "next_step": global_step, "identity": identity,
                     "training_config": config,
                     "trainable_state": {n: p.detach().cpu().clone() for n, p in trainable.items()},
                     "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                     "rng": rng_state(), "probe": probe(), "commit": metadata["commit"],
                     "steady_update_seconds": durations,
                     "peak_allocated_bytes": max(historical_peak_allocated, torch.cuda.max_memory_allocated()),
                     "peak_reserved_bytes": max(historical_peak_reserved, torch.cuda.max_memory_reserved())}
            path = attempt / f"step_{global_step:04d}.pt"
            temporary = path.with_suffix(".pt.tmp")
            with temporary.open("xb") as stream:
                torch.save(state, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            # Read back the complete payload and compare every trainable tensor.
            readback = torch.load(path, map_location="cpu", weights_only=False)
            validate_resume(readback, identity, config)
            if any(not torch.equal(readback["trainable_state"][n], p.detach().cpu()) for n, p in trainable.items()):
                raise RuntimeError("Checkpoint readback parameter mismatch")
            atomic_json(args.output / "latest_checkpoint.json", {"path": str(path.resolve()), "next_step": global_step,
                                                               "sha256": sha256_file(path)})
            emit("checkpoint", path=str(path), next_step=global_step, readback="PASS")
            return str(path.resolve())

        if args.resume:
            saved = torch.load(args.resume, map_location="cpu", weights_only=False)
            validate_resume(saved, identity, config)
            if set(saved["trainable_state"]) != set(trainable):
                raise ValueError("Resume adapter parameter keys differ")
            with torch.no_grad():
                for name, parameter in trainable.items():
                    if saved["trainable_state"][name].shape != parameter.shape:
                        raise ValueError(f"Resume parameter shape differs: {name}")
                    parameter.copy_(saved["trainable_state"][name].to(parameter.device))
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            global_step = saved["next_step"]
            durations = saved.get("steady_update_seconds", [])
            historical_peak_allocated = saved.get("peak_allocated_bytes", 0)
            historical_peak_reserved = saved.get("peak_reserved_bytes", 0)
            restore_rng(saved["probe"]["rng"])
            observed = probe()["values"]
            for name, expected in saved["probe"]["values"].items():
                if not math.isclose(observed[name], expected, rel_tol=1e-5, abs_tol=1e-5):
                    raise RuntimeError(f"Same-input reload loss differs: {name}: {observed[name]} vs {expected}")
            restore_rng(saved["rng"])
            emit("resume", next_step=global_step, same_input_loss="PASS", values=observed,
                 optimizer_state_entries=len(optimizer.state))
        if global_step >= args.steps:
            raise ValueError("Resume checkpoint has already reached requested total")
        finish = min(args.steps, global_step + args.stop_after) if args.stop_after else args.steps
        emit("ready", next_step=global_step, finish_step=finish, trainable_elements=sum(p.numel() for p in trainable.values()),
             frozen_elements=sum(p.numel() for p, _ in frozen.values()))
        latest = None
        attempt_updates = 0
        while global_step < finish:
            if time.monotonic() - start >= args.max_wall_time:
                raise TimeoutError("Attempt wall-time budget exhausted; last atomic checkpoint remains valid")
            torch.cuda.synchronize()
            step_start = time.monotonic()
            before = {n: p.detach().clone() for n, p in trainable.items()}
            optimizer.zero_grad(set_to_none=True)
            values = {"video": 0.0, "action": 0.0, "localization": 0.0, "localization_weighted": 0.0}
            for micro in range(args.gradient_accumulation):
                index = global_step * args.gradient_accumulation + micro
                loss, detail = losses_for(sample_for("trajectory_samples", index), index=index)
                if global_step == 0 and micro == 0:
                    action_loss = model.last_loss_tensors["action"]
                    gradients = torch.autograd.grad(action_loss, tuple(lora.values()), retain_graph=True, allow_unused=True)
                    norms = [g.detach().float().norm() for g in gradients if g is not None]
                    action_norm = float(torch.stack(norms).norm().item()) if norms else 0.0
                    if not math.isfinite(action_norm) or action_norm <= 0:
                        raise RuntimeError("Original action loss does not reach video LoRA")
                    emit("action_to_video_lora", norm=action_norm, connected_tensors=len(norms), status="PASS")
                    del action_loss, gradients, norms
                tensors = model.last_loss_tensors
                for component in ("video", "action"):
                    if component not in tensors:
                        raise RuntimeError(f"Missing original {component} loss")
                    values[component] += float(tensors[component].detach().item()) / args.gradient_accumulation
                (loss / args.gradient_accumulation).backward()
                del loss, detail
                clear()
                del tensors
                if localization_enabled:
                    local_loss, _ = losses_for(sample_for("localization_samples", index), True, index=index)
                    values["localization_weighted"] += float(local_loss.detach().item()) / args.gradient_accumulation
                    values["localization"] += float(model.last_loss_tensors["localization"].detach().item()) / args.gradient_accumulation
                    (local_loss / args.gradient_accumulation).backward()
                    del local_loss
                    clear()
            grads = [p.grad for p in trainable.values() if p.grad is not None]
            if not grads or any(not bool(torch.isfinite(g).all()) for g in grads):
                raise FloatingPointError("Missing or non-finite trainable gradients")
            grad_norm = float(torch.nn.utils.clip_grad_norm_(list(trainable.values()), args.max_grad_norm).item())
            if not math.isfinite(grad_norm) or grad_norm <= 0:
                raise FloatingPointError("Zero or non-finite gradient norm")
            check_frozen()
            optimizer.step()
            scheduler.step()
            delta = {"lora": 0.0, "heads": 0.0}
            with torch.no_grad():
                for name, parameter in trainable.items():
                    if not bool(torch.isfinite(parameter).all()):
                        raise FloatingPointError(f"Non-finite updated parameter: {name}")
                    group = "lora" if "lora" in name.lower() else "heads"
                    delta[group] = max(delta[group], float((parameter - before[name]).abs().max().item()))
            del before
            if delta["lora"] <= 0 or (localization_enabled and delta["heads"] <= 0):
                raise RuntimeError(f"Required parameter group did not change: {delta}")
            global_step += 1
            attempt_updates += 1
            check_frozen()
            torch.cuda.synchronize()
            duration = time.monotonic() - step_start
            if attempt_updates > args.warmup_steps:
                durations.append(duration)
            emit("update", optimizer_step=global_step, losses=values, grad_norm=grad_norm,
                 parameter_max_abs_change=delta, frozen_parameters="PASS", update_seconds=duration,
                 warmup=attempt_updates <= args.warmup_steps, accumulation=args.gradient_accumulation,
                 native_sample_indices=[((global_step - 1) * args.gradient_accumulation + m) % len(manifest["trajectory_samples"])
                                        for m in range(args.gradient_accumulation)],
                 native_stream_seeds=[random_stream_seed(args.seed, "native", (global_step - 1) * args.gradient_accumulation + m)
                                      for m in range(args.gradient_accumulation)] if args.random_stream == "per_update_v1" else None,
                 peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())
            if global_step % args.save_every == 0 or global_step in milestones or global_step == finish:
                latest = checkpoint()
        summary = {"status": "PASS" if global_step == args.steps else "INCOMPLETE", "optimizer_steps": global_step,
                   "requested_total": args.steps, "checkpoint": latest, "same_node_resume": bool(args.resume),
                   "cross_node_resume": "NOT_RUN", "research": "INCONCLUSIVE", "steady_samples": len(durations),
                   "steady_update_seconds_mean": sum(durations) / len(durations) if durations else None,
                   "peak_allocated_bytes": max(historical_peak_allocated, torch.cuda.max_memory_allocated()),
                   "peak_reserved_bytes": max(historical_peak_reserved, torch.cuda.max_memory_reserved()),
                   "wall_seconds": time.monotonic() - start}
        atomic_json(attempt / "summary.json", summary)
        emit("completed", **summary)
        return 0
    except Exception as error:
        failure = {"status": "FAIL", "optimizer_steps": global_step, "error": str(error),
                   "exception": type(error).__name__, "traceback": traceback.format_exc(),
                   "wall_seconds": time.monotonic() - start}
        atomic_json(attempt / "failure.json", failure)
        emit("failure", **{k: v for k, v in failure.items() if k != "traceback"})
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_alarm)
        log.close()


def main():
    return run(parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
