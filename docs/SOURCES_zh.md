# 来源、版本与清理依据

[English](SOURCES.md) · [首页](../README_zh.md)

## 上游代码

- [Fast-WAM](https://github.com/yuantianyuan01/FastWAM)：导入的上游 commit 为 `7faa71108368fbb3b6885649f112af607427a2d4`（整理时的本地 `upstream/main`）；本项目整理起点为 merge `755ca3885d651928e8cfb947eee5b56d1fa46bb5`。
- 本地 `upstream-base-7faa711` 标签只标记来源，不代表实验验证。原历史保留；原 README 可用 `git show upstream-base-7faa711:README.md` 或 `README_zh.md` 查阅。
- [LICENSE](../LICENSE) 与源码许可声明未改，保留代码的许可声明不变；退役的 RoboTwin 代码及其许可仍可通过 Git 历史找回。
- [VLA-CF](https://github.com/yuffish/VLA-CF) 提供此前2026-11-29归档的任务/条件定义。当时没有记录上游 commit，因此保存实际核查过的快照，不宣称它是最新版本。

## 历史实验依据

E001 来自前序报告；E002 根据2026-11-28/29轨迹逐条件标记重算。本次把已有轻量汇总及条件/BDDL 快照纳入[结果目录](../results/libero_cf_baseline/suite_metrics.json)。参数化核查脚本改自用户此前本地 `output/fastwam-cf-review/audit_results.py`，已知映射限制见[研究日志](research_log_zh.md)，没有导入实际 CF 运行适配器。设备相关路径只放在被忽略的 `.agents/local.json`。

## 用户提供的管理参考

检查了压缩包内 AGENTS、engineering 约定、SPEC/DESIGN/ROADMAP/SOURCES、研究流程、运行收据/比较实现及其行为测试。用[压缩包及文件哈希](reference_provenance.json)定位参考；未复制或运行 AIRBOT 代码与硬件流程。

采用：明确文档职责、单一活动计划、按证据验收、分开工程与研究状态、固定对照条件、保留失败、分开训练/评估/绘图、限制产物膨胀、追踪来源版本。适配：简体中文+英文、Asia/Shanghai 日期、LIBERO 任务/指令指标、标准库离线检查。暂缓：待真实集成实验入口存在后，再实现运行收据与 HPC 调度。未引入：AIRBOT 资产、PACE 专用阈值、Docker/硬件/发布约定及无关模型代码。

## 清理决策

根 README 改为本项目研究入口，移除上游发布公告及 RoboTwin 使用说明；有用的 LIBERO 安装、权重、训练和评估说明保留在[使用文档](usage_zh.md)。不再维护一份完整上游 README 副本。

保留核心/模型变体/数据实现、LIBERO 评估、相关配置和训练脚本、许可声明与 Git 历史。用户于2026-12-01确认后，删除 `experiments/robotwin/`、`third_party/RoboTwin/`、`configs/sim_robotwin.yaml`、`configs/data/robotwin.yaml` 和三份 `configs/task/robotwin_*` 配置。引用局限在这条专用链，LIBERO 与共享 runtime 没有导入被删除的第三方树。共享数据预处理（含三相机布局选项）保留；后续可扩展其他 benchmark，不是永久只做 LIBERO/CF。将上游对 `tests/`、`results/` 的整体忽略改为针对性规则，移除权重文件例外。按职责与依赖清理，不按文件时间删除。
