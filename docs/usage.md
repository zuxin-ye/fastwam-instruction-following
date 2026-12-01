# Usage: inherited Fast-WAM / LIBERO procedures

[简体中文](usage_zh.md) · [Home](../README.md)

These procedures are extracted from the imported upstream README at `7faa71108368fbb3b6885649f112af607427a2d4`, adapted to a one-GPU example. They were not installed or GPU-tested during this maintenance task. Check compatibility with the allocated HPC GPU/driver and record the actual environment. Do not replace an existing working environment solely to match this page.

## Environment

```bash
# Linux / NVIDIA GPU environment; run from repository root.
conda create -n fastwam python=3.10 -y
conda activate fastwam
pip install -U pip
pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 --extra-index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

Install the simulator following [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), using the version matching the experiment. The imported instructions use `mujoco==3.3.2`. Pin the benchmark commit in actual runs. The package dependencies target CUDA, not this Mac's standard-library audit environment.

## Model preparation

The upstream procedure includes ActionDiT preprocessing and downloading a released checkpoint with its paired action statistics. `huggingface-cli` comes from `huggingface-hub` in the package dependencies. Model backbone/text assets may also be downloaded by the inherited loader; record their resolved versions and hashes.

```bash
mkdir -p checkpoints
export DIFFSYNTH_MODEL_BASE_PATH="$(pwd)/checkpoints"
python scripts/preprocess_action_dit_backbone.py \
  --model-config configs/model/fastwam.yaml \
  --output checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt \
  --device cuda --dtype bfloat16
huggingface-cli download yuanty/fastwam \
  libero_uncond_2cam224.pt libero_uncond_2cam224_dataset_stats.json \
  --local-dir ./checkpoints/fastwam_release
```

Do not assume newer optional-IDM weights or a different scheduler shift reproduce an older checkpoint. The inherited instructions use shift 5.0 for the older `libero_uncond` release; optional-IDM uses its own task/config and documented setting. Confirm the actual checkpoint protocol before comparison.

## Data and training

Download the original preprocessed [LIBERO data](https://huggingface.co/datasets/yuanty/LIBERO-fastwam); extract the four suite archives under `data/libero_mujoco3.3.2/` to obtain `libero_10_no_noops_lerobot`, `libero_goal_no_noops_lerobot`, `libero_object_no_noops_lerobot`, and `libero_spatial_no_noops_lerobot`. See [data config](../configs/data/libero_2cam.yaml); LeRobot v3 uses [its separate config](../configs/data/libero_2cam_lerobot_v30.yaml).

Generate the text embedding cache for the selected training task, then train. This is a launch example, not an approved experiment budget or a claim that one GPU fits all settings. Set batch size/accumulation and the budget explicitly before running.

```bash
python scripts/precompute_text_embeds.py task=libero_uncond_2cam224_1e-4
bash scripts/train_zero1.sh 1 task=libero_uncond_2cam224_1e-4
```

For a new dataset, the inherited instructions set `pretrained_norm_stats` to `null` for initial computation, then reuse the generated `dataset_stats.json`. Never substitute another checkpoint's action statistics.

## Ordinary LIBERO evaluation

The following uses one GPU; the original manager default is eight. Its configured suites and trial counts determine the run budget. This command evaluates ordinary LIBERO, not LIBERO-CF.

```bash
python experiments/libero/run_libero_manager.py \
  task=libero_uncond_2cam224_1e-4 \
  ckpt=./checkpoints/fastwam_release/libero_uncond_2cam224.pt \
  EVALUATION.dataset_stats_path=./checkpoints/fastwam_release/libero_uncond_2cam224_dataset_stats.json \
  EVALUATION.sigma_shift=5.0 MULTIRUN.num_gpus=1
```

For your own weights, select the corresponding task, checkpoint and statistics together. Results are written under `evaluate_results/`. Keep the exact resolved configuration and code identity with each run.

## LIBERO-CF audit, not rollout execution

The deployed CF server/adapter and `run_cf.sh` used for E002 are external and absent from this checkout. Recover and version those files before claiming the repository can launch CF evaluations. The available offline audit accepts original trajectory JSON and archived conditions:

```bash
python3 scripts/instruction_following/audit_cf.py --help
```

Use explicit `--rollouts` and a **new** `--output` directory; see [workflow](workflow.md). It reconstructs historical per-condition metrics, including their limitations, without loading model weights.
