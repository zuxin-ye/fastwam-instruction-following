# Single-A800 LDS feasibility

[简体中文](lds_a800_zh.md) · [Active plan](../.agents/plans/PLAN.md)

This adapter retains the released FastWAM video/action flow-matching objective and adds an independent localization pass. A complete optimizer update accumulates both passes before stepping. Changed-instruction localization queries have no action or future-video targets.

The initial adaptation uses rank-4 LoRA on video self/cross-attention projections, frozen video/action base weights, and position-shared linear localization heads at layers 4/14/24 (zero-indexed). Heads read the current frame in the left main-camera grid. The 224×448 two-camera image maps to a 7×14 token grid (measured VAE latent 14×28, then 2×2 patches); only its left half receives localization supervision. This is a coarse token-level adaptation, not an exact reproduction of the upstream 4×4 sub-cell fine head. Region-balanced target/competitor/background weights are 0.50/0.45/0.05; λ is fixed at 0.25 for this bounded engineering run, without a λ warm-up. Layer/rank/loss settings are feasibility choices, not validated optima.

References: [official LDS implementation](https://github.com/RuFlect-Intelligence/Linear-Decodability-Supervision), [released native FastWAM data](https://huggingface.co/datasets/yuanty/LIBERO-fastwam). No upstream LDS code is vendored. Data preparation uses a pinned dataset revision and simulator instance segmentation. Development samples are reused for feasibility; no held-out or behavioral-improvement claim follows.

`prepare_lds_data.py` selectively prepares native samples and separate localization queries. `precompute_lds.py` caches frozen VAE/text outputs and released-checkpoint action/state normalization. It preserves native 32-action/9-video-frame sampling and the existing text-padding convention. It never caches trainable video representations. Heavy data, encodings, checkpoints and machine-specific arguments stay outside Git.

`train_lds.py` is an opt-in runner. It strictly loads released weights before injecting adapters, uses FP32 adapter parameters with BF16 autocast, and checkpoints each joint layer without detaching the frozen action expert. It bypasses the legacy trainer's full-DiT unfreezing and unconditional DeepSpeed-plugin access. The existing generic training/inference path remains the default.

The runner records isolated action-loss gradients into video LoRA, every complete optimizer step, finite losses/gradients, LoRA/head changes, frozen-parameter checks, peak memory and steady update timing excluding initial warm-up. Timing includes any disclosed concurrent GPU workload. Atomic checkpoints contain adapters, optimizer, scheduler, RNG and data/base identities. Resume verifies same-input losses, then continues the same logical step count; this does not establish cross-node recovery.

Use `--steps 50 --stop-after 1` for the first complete update, then `--steps 50 --resume <saved-state>` to continue to 50 total. Read `--help` and the active plan before launching. Actual commands and resolved configurations live in each ignored run's `attempt_*/execution.json`; attempts never share logs or overwrite old evidence. Engineering feasibility and policy quality are separate acceptance decisions.

## Acceptance on 2026-12-08

The [summary JSON](../results/lds_a800_feasibility/summary.json) and [update CSV](../results/lds_a800_feasibility/updates.csv) establish 50/50 complete updates and same-node save/reload/continue. Peak allocated memory was 12.57GiB; 47 steady updates averaged 1.036s. First10/last10 medians were 0.00764/0.00117 for action, 0.7128/0.4525 for localization, and 0.0385/0.0388 for video. Noise/timesteps were resampled, and a reused-window trend is not a behavioral evaluation. CF/ordinary LIBERO evaluation and cross-node resume were not run; instruction-following improvement is unproven.
