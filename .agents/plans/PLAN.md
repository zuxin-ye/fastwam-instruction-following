# LDS / A800：50–100 次完整训练更新 / Full training updates

## §0 进度与交接 / Current state and handoff

- **初始化验收 / Initialization acceptance：PASS**（2026-12-07，America/Toronto）。交付版本 `4b7c77e5048edf01aa21ab9f9743d0e4bb700313` 已由 Mac 提交、正常 push 至 GitHub `chore/project-setup`，并在 HPC 新根检出；三处 HEAD 一致，Mac/HPC 离线项目检查 PASS，PLAN 的 SHA256 一致。后续本条记录更新仍同步同一分支；实际最新版本查询 HEAD。未合并 main，旧仓库/部署保留，GPU 训练 NOT_RUN。/ The delivery revision matched on Mac, GitHub and HPC; offline checks and plan hashes passed. This acceptance note is synchronized on the same branch; query HEAD for the latest record revision. Main was not merged and no training ran.

- **当前目标 / Goal**：按 V2 的 LDS 主线提升 Fast-WAM 语言遵循；最近目标是单卡 A800 完成 50–100 次完整优化器更新。TF-CAG、C1–C5、LDS+CAG 均排除；RoboTwin 不因 V2 可选列表恢复。/ Follow the V2 LDS route toward instruction following; immediate target: 50–100 full optimizer updates on one A800. TF-CAG and its combinations are excluded; RoboTwin is not reintroduced.
- **本轮边界 / This turn**（2026-12-08）：用户已授权主 Agent 继续实施并先完成50次参数更新。工作分支 `experiment/lds-a800`；允许必要小数据准备、适配、GPU更新与分支同步，不合并main，不扩大到100次或正式效果实验。先1次真实完整更新、保存并重新加载后接续至总计50次。诊断每次15分钟、最多3次；正式50步attempt最长2小时，到限保存已完成状态并报告；异常停止后先查因，不盲重试。/ The user now authorizes implementation through 50 full updates. Use the LDS branch, prepare necessary data and adapters, verify one update and save/reload, then continue to 50 total. Diagnostic attempts: at most three, 15 minutes each; full-run attempt: at most two hours. Stop and investigate invalid gradients, OOM or misalignment before retrying. No 100-step extension, main merge or efficacy experiment.
- **已验证 / Verified**：现有 SSH socket 可复用；GPU 为 A800-SXM4-80GB（81920 MiB），驱动 570.86.10。新项目根为 HPC `~/project/fastwam-instruction-following`；旧部署 `~/fastwam_work` 保留。旧 FastWAM `main` 为 `7faa71108368fbb3b6885649f112af607427a2d4`、干净；LIBERO `8f1084e3132a39270c3a13ebe37270a43ece2a01`；VLA-CF `8280a500a01f7f7d45efe202cb416ca362aa8c1a` 有未跟踪 `eval/main_cf_resume_ood.py`，归属未确认、不修改。/ Socket and GPU verified. Preserve the old deployment and its untracked work.
- **版本与修改 / Version and changes**：本地起点 `chore/project-setup`、`3802ae45f913e6601de3f9dd88380d1e0079fd1c`，工作区和暂存区干净。本轮仅入口、规范、路线和计划变化；源码、配置、历史实验不变。当前版本以 `git rev-parse HEAD` 为准，初始化提交消息为 `Initialize LDS A800 project and shared execution plan`。Mac、HPC 与 GitHub 使用同一分支版本；保存与 push 是否成功以实际核查结果为准。/ The baseline was clean; this change affects project records only. Query HEAD for the actual version and verify every synchronization destination.
- **环境与运行中任务 / Environment and processes**：候选环境 `~/fastwam_work/.venv`：Python 3.10.13、torch 2.7.1+cu128、accelerate 1.12.0、transformers 4.49.0；peft/deepspeed 未安装，不预判两者均必须安装。未加载 torch 或模型。已有 gpu-load-monitor（盘点 PID 52807/52879，其中后者 GPU 占约494 MiB）保留；后续重新核查其负载对计时的影响，不擅自停止。盘点未见 FastWAM 训练进程；本项目未启动作业。/ Package metadata inspected without model execution. Preserve the existing monitor; recheck live processes before GPU work.
- **关键缺口 / Unknowns**：旧源码的配置数据目录 `~/fastwam_work/FastWAM/data` 不存在；不等于其他位置没有轨迹。训练轨迹与定位 bundle 的位置/身份、划分、图像到 token 对齐、LoRA/辅助头实现和训练配置尚未确认。现有权重/统计文件存在，但本轮未重新计算大文件哈希或验证训练加载。训练/保存/恢复全部 NOT_RUN，研究效果 INCONCLUSIVE。/ Dataset readiness, localization labels, splits, token alignment, adaptation and training configuration remain unverified. File presence is not loadability or full training-state recovery.
- **证据 / Evidence**：本地与 HPC 的 `.agents/runs/initialization-20261207/inventory.json` 保存时间、命令及原始输出；`previous-plan.md` 仅为旧计划归档，不是活动待办。`.agents/sources/manifest.json` 登记附件快照和哈希。这些本机材料不进公共 Git；本节保留可公开核查摘要。/ Raw inventory and source snapshots stay outside Git; this section is the shared summary.
- **当前下一节点 / Next milestone**：N1进行中；三项并行：核心LoRA/定位/重计算、原始LIBERO小数据+仿真分割标签、独立训练与恢复runner。主Agent整合预编码与GPU验收。N1→N2→N3在本次授权内汇报后继续，50步与同节点保存重载验证后结束。/ N1 is in progress with three bounded sub-agent tasks; the main agent integrates preprocessing and GPU validation. Continue through N2/N3 under this authorization and stop after 50 updates plus same-node save/reload validation.
- **本轮就绪证据 / Readiness evidence**：原始Object episode0（HF `ee018b997c430bb12b5bf3c892d744798c5a2f91`）1条真实轨迹，保持33原帧→9视频帧/32动作；2条同图换目标查询由LIBERO init0/settle30实例分割生成。只下载约22.6MB必要文件及显式视频前缀，33帧时间戳解码通过，整视频未验。主Agent已看叠图；HPC3项模型梯度/重计算/标签边界测试、3项数据测试及4项runner防错测试PASS。冻结特征预编码进行中；真实optimizer更新仍0。适配固定rank4、视频self/cross qkvo、层4/14/24 coarse token头、λ.25、target/other/bg=.50/.45/.05；不是官方fine4x4头完全复刻。/ Real native data and simulator labels are verified on a small development-only set; required CPU contracts passed on HPC. Frozen-feature preparation is running; real optimizer updates remain zero. The coarse FastWAM LoRA adaptation is not an exact fine-head reproduction and establishes no behavioral gain.
- **实测几何修正 / Measured geometry correction**：VAE38空间stride16，RGB224×448→latent14×28→DiT patch2得到token7×14（主相机7×7），此前静态14×28 token假设已撤销。原始冻结特征不变，标签按实测网格CPU重聚合到`data/lds_encoded_v2`；两query目标加权质量均.5、右半无效，检查PASS。保留v1以记录准备阶段负结果；尚未用于任何参数更新。/ Actual encoding establishes a 7×14 token grid, superseding the earlier assumed 14×28 grid. Frozen features were reused and labels regenerated on CPU; no optimizer update used the old geometry.
- **协作与同步 / Collaboration and synchronization**：主 Agent 负责此唯一计划、验收、整合与汇报；子 Agent 做边界清楚的只读追踪/复核，实施时分配文件归属。初始化已有独立子 Agent 复核 L3 条件。此文件是随 Git 同步的唯一逻辑计划，HPC 执行时更新，Mac 同步核查再 push；不另建看板/日报。连接细节只放各机器忽略的 `.agents/local.json`。不自动后台监控。/ The main agent owns the plan and integration. Delegate bounded independent work; synchronize this one plan through Git and keep machine-specific access outside Git.

## 范围与来源 / Scope and sources

需求见 [SPEC](../../docs/SPEC_zh.md) / [English](../../docs/SPEC.md)，既有维护规则见 [workflow](../../docs/workflow_zh.md) / [English](../../docs/workflow.md)，源代码归属和保存恢复限制见 DESIGN。阅读入口为仓库 AGENTS → README/SPEC → 本文件 §0。已有许可、历史、用户修改、无新增反事实动作示范等约束继续有效。

The existing specification, workflow, license, history and user work remain protected. Counterfactual localization queries may carry target labels, but cannot reuse the original trajectory as a correct action label for a changed instruction.

用户提供的 V2 仅复用 LDS 的 L1–L6 与评估定义；其 TF-CAG 路线、旧资源描述和旧行动顺序不构成当前任务。实测硬件为 A800 80GB。只从新实验记录配置，不为本任务追查旧日志/视频或强制重跑历史基线。L4/L5 用新协议比较，无须先复原全部历史实验。

Use the V2 LDS milestones and evaluation definitions, with TF-CAG removed and hardware corrected to the measured 80GB card. Record provenance for new experiments; do not make recovery of deleted historical artifacts a prerequisite. L4/L5 require comparable new protocols rather than a historical rerun.

## 节点、入口与验收 / Milestones and acceptance

### N1 — L1/L2 最小就绪 / Minimal data and wiring readiness — NOT_RUN

- 在新工作根核对实际 checkout 与版本，选定起始权重和动作归一化统计、记录可恢复源码与文件身份。`scripts/train.py` 与 Hydra 配置是现有入口；尚无已验证 LDS 命令，不能原样启动旧训练配置（task 默认 batch_size=16）。/ Verify source, starting weights and normalization identity. Existing train.py/Hydra is only a candidate entry; no validated LDS command exists, and the old task default batch size is 16.
- 追踪少量原始轨迹与定位查询：图像、指令、目标和候选区域均可追溯，确定训练/开发/最终测试划分。换指令无动作真值时只算定位损失。核对主相机缩放、裁剪、拼接与 token 网格，并保存叠图。/ Trace real trajectory/localization samples and splits; changed instructions without matching demonstrations receive localization loss only. Verify image/token correspondence with overlays.
- 明确视频/动作 Flow Matching 加定位损失的接线，定位头读出层、LoRA 范围、λ、学习率和累积次数；不把建议值伪装成已采用配置。完成证据为样例清单、叠图、调用/梯度路径与解析配置。范围为小数据就绪和必要适配，GPU 验证须另在后续实施轮明确。/ Freeze the actual loss path, adaptation scope and configuration. Evidence: sample manifest, alignment overlays, traced gradient path and resolved config. Do not invent a ready-to-run LDS command.

### N2 — L3 的一次完整更新 / One full update — NOT_RUN

候选起点是 BF16、微批次1、梯度累积/重计算，预计算冻结文本与必要的 VAE 特征；按实际实现确定配置。冻结动作 expert 参数不等于 no_grad；原动作损失须经过动作计算传回视频 LoRA，不得 detach 或永久缓存可训练视频表示。每次完整更新同时含原视频、动作和定位损失，顺序反向可累积到同一次 optimizer.step。单独隔离原动作损失，证明它对视频 LoRA 的梯度非零且有限，避免总损失中的定位梯度掩盖动作分支断路；再证明完整更新的参数确实改变，冻结模块保持冻结；检查一次完整状态保存、重载及接续更新。

Candidate settings are BF16, microbatch one, accumulation and checkpointing, with frozen text/VAE preprocessing where applicable. Preserve the action-loss gradient to video LoRA. One optimizer update must include original video/action and localization losses. Isolate the original action loss and prove its finite, nonzero gradient into video LoRA so localization gradients cannot mask a disconnected action path; then prove full-update parameter changes; verify saved training state and resumed updating separately from loading weights.

### N3 — L3 的 50–100 次连续更新 / 50–100 consecutive updates — NOT_RUN

按 optimizer 真正更新计数，不按微批次数；先做50次，是否扩到100次由就绪测量和后续明确运行范围决定。通过标准：无 OOM/NaN/Inf；三类损失均参与、LoRA 梯度及参数更新有效；保存、重载并继续更新成功。报告全过程峰值显存、剔除初始化/编译预热后的稳定完整更新平均耗时、累积次数、损失趋势、额外保存/评测开销及并发负载。50–100 次不要求基准提升，不能用只训头、只前向或只定位替代。

Count actual optimizer updates. Start with 50; any extension to 100 follows the later authorized run scope. Report full-run peak memory, steady complete-update timing excluding initialization/compile warmup, accumulation, loss trends and checkpoint/reload evidence. Engineering feasibility is separate from behavioral improvement.

运行前固定 wall-time/尝试预算和停止条件；本轮不编造预算。OOM、非有限梯度/损失、错误梯度路径或标签错位时停止并保留失败证据，不自动重试长任务。完整状态与仅权重加载分别报告；跨节点恢复只有真实完成循环后才可 PASS。独立试次不覆盖旧输出。

Freeze runtime/attempt bounds before launch rather than inventing them here. Stop on invalid gradients/losses, OOM or alignment failures and preserve evidence. Do not claim cross-node recovery from same-node reload. Keep attempts and outputs distinct.

### N4 — L4/L5 后续效果验证 / Subsequent efficacy evaluation — NOT_RUN

仅在 L3 实测后定预算。A 原模型、B 原损失续训、C 原损失+LDS；B/C 从同一初始权重重新开始，不沿用 L3 试跑结果。匹配更新范围、次数、原数据暴露量和优化设置，披露定位额外计算。锁定配置后评估 CF 的 FG/FS/BG/BS 和普通 LIBERO 能力；开发/最终测试分开，不把 episode 当训练 seed。L6 扩展与 Astra 均后置。

Budget after L3 measurements. Restart B/C from the same original checkpoint; match update scope, count and original-data exposure, and disclose LDS cost. Lock configurations before final evaluation, measure instruction following and retained LIBERO ability, and separate development from final testing. L6/Astra remain later work.
