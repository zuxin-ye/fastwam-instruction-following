# FastWAM 语言指令遵循研究

2026-12-15 · [LIBERO-CF 阶段一对照实验](docs/lds_a800_zh.md)已授权执行。当前状态见[活动计划](.agents/plans/PLAN.md)。

[English](README.md) | [简体中文](README_zh.md)

这是基于 [Fast-WAM](https://github.com/yuantianyuan01/FastWAM) 的个人研究项目，研究语言指令如何影响机器人动作。当前主要用 LIBERO / LIBERO-CF 验证，后续可按需要扩展其他 benchmark；后续在策略接口和可比评估稳定后接入 Astra。

维护由明确任务交接触发，授权范围内可本地提交，见[工作流程](docs/workflow_zh.md)。run/attempt 记录目前为人工维护；HPC 连接、CF 执行与跨节点恢复须分别核实。未配置后台监控。

当前主线：**LDS 适配 → 单卡 A800 的50–100次完整优化器更新 → 受控效果验证**。TF-CAG 已排除。当前状态和验收见[唯一活动计划](.agents/plans/PLAN.md)。源码与轻量记录经 GitHub 同步；数据、权重和机器连接设置留在 Git 外。初始化不启动训练。

2026-12-08 工程节点已通过：A800完成50次完整LDS适配更新及同节点保存重载接续；[结果与限制](docs/lds_a800_zh.md)。尚未验证语言遵循或基准效果提升。

## 目标与当前证据

- 在不构造反事实训练示范的前提下提升语言遵循；仍使用反事实任务进行**评估**。
- 历史普通 LIBERO 复现：**388/400（97.0%）**，数字来自前序报告。
- 历史 LIBERO-CF：**40/500 忠实成功（8.0%）**；指定旧目标对照条件成功 **226/500（45.2%）**。
- 两轮任务和环境不同，差值不能当作纯语言因素的控制变量实验。Spatial 第14、15任务的指令来源仍待核对。
- 本仓库目前新增项目说明、历史证据索引与离线核查工具。语言遵循改进模型及 Astra 接入尚未在此实现或验证。

数字与来源以[实验总表](results/experiment_index.csv)和[研究日志](docs/research_log_zh.md)为准。

## 从哪里开始

| 需求 | 入口 |
| --- | --- |
| 安装、权重准备、训练、普通 LIBERO 评估 | [使用文档](docs/usage_zh.md) |
| 研究边界与验收 | [需求规范](docs/SPEC_zh.md) |
| 代码归属与接口设计 | [设计说明](docs/DESIGN_zh.md) |
| 阶段与已确认里程碑 | [路线图](docs/ROADMAP_zh.md) |
| 日常记录与维护 | [工作流程](docs/workflow_zh.md) |
| 来源、许可与清理依据 | [来源说明](docs/SOURCES_zh.md) |
| 给代码代理的约定 | [AGENTS.md](AGENTS.md) |

```bash
# 仅使用 Python 标准库进行离线仓库检查，不启动 GPU 工作。
python3 scripts/instruction_following/check_project.py
```

## 目录职责

```text
src/fastwam/                    # 上游核心；研究改动在负责该行为的实现附近进行
configs/                       # Hydra 模型、数据与任务配置
scripts/                       # 训练工具；instruction_following/ 为本项目核查工具
experiments/libero/            # 普通 LIBERO 评估，不是外部 CF 适配服务
results/                       # 纳入 Git 的轻量历史指标与实验索引
docs/                          # 英文与简体中文成对维护的文档
.agents/plans/PLAN.md           # 唯一共享活动计划，随 Git 保存
```

## 版本与归属

`main` 为项目可用主线；`chore/project-setup` 用于本轮整理。以后真正开始 LDS 方法时再建 `experiment/lds-a800` 等实验分支，独立验证并评审后再决定合并，无须长期另建官方代码分支。

`upstream/main` 与 `upstream-base-7faa711` 用于定位导入的上游代码；起点标签**不是**已验证的实验基线。详情见[来源记录](docs/SOURCES_zh.md)。保留原始 Git 历史与 [MIT 许可证](LICENSE)。Fast-WAM 作者为 Tianyuan Yuan、Zibin Dong、Yicheng Liu、Hang Zhao，见[论文](https://arxiv.org/abs/2603.16666)。本项目新增工作与官方能力分开署名和说明。
