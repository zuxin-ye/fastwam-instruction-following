# 使用说明：从上游提取的 Fast-WAM / LIBERO 流程

[English](usage.md) · [首页](../README_zh.md)

本页提取自导入的上游 `7faa71108368fbb3b6885649f112af607427a2d4` README，调整为单卡示例。本轮未安装环境或验证 GPU 命令。实际使用前核对学校 HPC 分配的 GPU/驱动兼容性并记录环境；不必为了匹配本页替换已经可用的环境。

## 环境

```bash
# Linux / NVIDIA GPU environment; run from repository root.
conda create -n fastwam python=3.10 -y
conda activate fastwam
pip install -U pip
pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 --extra-index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

按 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) 安装与实验一致的仿真版本。导入的说明使用 `mujoco==3.3.2`，实际运行需固定 benchmark commit。项目依赖针对 CUDA；Mac 上的标准库离线审计不需要安装这些依赖。

## 模型准备

上游流程包含 ActionDiT 预处理，以及下载 release 权重和配套动作统计。`huggingface-cli` 来自项目依赖中的 `huggingface-hub`。模型加载器可能继续下载 backbone/文本资源，需记录实际解析的版本和哈希。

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

不能默认新版 optional-IDM 权重或不同 scheduler shift 能复现旧权重。导入说明对旧版 `libero_uncond` release 使用 shift 5.0；optional-IDM 使用其专用 task/config 和对应参数。比较前核对实际权重协议。

## 数据与训练

从[原版 LIBERO 预处理数据](https://huggingface.co/datasets/yuanty/LIBERO-fastwam)下载四套件压缩包，解压到 `data/libero_mujoco3.3.2/`，得到 `libero_10_no_noops_lerobot`、`libero_goal_no_noops_lerobot`、`libero_object_no_noops_lerobot`、`libero_spatial_no_noops_lerobot`。见[数据配置](../configs/data/libero_2cam.yaml)；LeRobot v3 使用[另一份配置](../configs/data/libero_2cam_lerobot_v30.yaml)。

先为所选任务生成文本 embedding cache，再训练。下列命令只是启动示例，不是已批准的实验预算，也不保证所有设置都能放进单卡。实际运行前明确 batch size、梯度累积和预算。

```bash
python scripts/precompute_text_embeds.py task=libero_uncond_2cam224_1e-4
bash scripts/train_zero1.sh 1 task=libero_uncond_2cam224_1e-4
```

新数据集按导入说明先将 `pretrained_norm_stats` 设为 `null` 计算统计，再使用生成的 `dataset_stats.json`；不要混用其他权重的动作统计。

## 普通 LIBERO 评估

下例指定单卡，原 manager 默认为8卡；套件和试验次数由配置决定。该命令评估普通 LIBERO，不是 LIBERO-CF。

```bash
python experiments/libero/run_libero_manager.py \
  task=libero_uncond_2cam224_1e-4 \
  ckpt=./checkpoints/fastwam_release/libero_uncond_2cam224.pt \
  EVALUATION.dataset_stats_path=./checkpoints/fastwam_release/libero_uncond_2cam224_dataset_stats.json \
  EVALUATION.sigma_shift=5.0 MULTIRUN.num_gpus=1
```

评估自己训练的权重时，一起指定对应 task、checkpoint 和统计文件。输出位于 `evaluate_results/`。每次运行保留解析后的完整配置和代码身份。

## LIBERO-CF 离线核查，不启动 rollout

E002 使用的外部 CF server/adapter 及 `run_cf.sh` 不在当前 checkout。先找回并纳入版本管理，才能声称仓库能启动 CF 评估。当前离线工具读取原始轨迹 JSON 和归档条件：

```bash
python3 scripts/instruction_following/audit_cf.py --help
```

显式指定 `--rollouts` 和**新的** `--output` 目录，见[维护流程](workflow_zh.md)。它重算历史逐条件指标并保留限制，不加载模型权重。
