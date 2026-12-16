# FastWAM LDS · LIBERO-CF

## §0 进度与交接 / Current state and handoff

**2026-12-16 UTC · 1024 步续测 / Resume at 1024**。B/C 已各完成 1024 次训练且配对检查通过，128、512 步测评已完成。A40 中断时保留 B 142、C 131 个完整回合及视频。用户授权先在 A800 同时试 8 路，B/C 各 4 路共享各自推理服务，后续 A40 加入同一队列。只补 358 + 369 个回合。根目录 `runs/lds-BC-1215/resume-1024/`，只使用这个队列。加入前检查 `lanes/` 进程及 `claims/` 归属，勿重跑旧全套脚本。保留外部服务。见[续测说明](../../docs/lds_a800_zh.md)。
Both training arms passed 1024 steps. Evaluations at 128 and 512 passed coverage checks. After the A40 interruption, keep all 273 verified episodes. Test four simulators per arm on A800. Additional A40 workers must join the same queue for unclaimed tasks only. See [resume procedure](../../docs/lds_a800.md).

- 03:45 UTC · 8 路均已产出并校验视频。共 284/1000（B 147，C 137），含续测新增 11/727。A800 两个独立服务使用 `3288462`，仿真程序使用 `bbbe560`；新增 11 个回合中模型请求约占 8% 时间，CPU 持续触及 8 核上限，显存约 57.75/80 GiB。用户希望条件合适时达到每组 6 路。优先在 A40 重新连通后按每组加 2 路，复用同一清单，先核对硬件、原进程和未领取任务。禁止重建队列。/ At 03:45 UTC all eight workers had published validated output. B 147 and C 137 include 11 new episodes. A800 servers use `3288462`, workers use `bbbe560`. CPU saturated its 8-core quota with only about 8% of worker time in model requests. Prefer adding two workers per arm on A40 after verifying reconnection and unclaimed tasks. Never reinitialize the shared queue.

### 历史节点 / Earlier milestones

2026-12-15 用户批准阶段一，执行中。A 复用 E002，B/C 从同一发布模型分别训练 1024 次。单卡 A800 顺序训练，双 A40 分卡评测。协议与结果边界见 [中文](../../docs/lds_a800_zh.md) / [English](../../docs/lds_a800.md)。不动 TF-CAG、真机与历史部署。当前阶段不做 2500 回合大测。
Phase one authorized 2026-12-15. Reuse E002. Run matched B/C arms from release weights on one A800 with two independent A40 evaluation workers. Exclude TF-CAG, real robots and full 2500-episode runs.

- 主 Agent 负责版本、A 组复算、原始窗口、整合与运行。子 Agent 分别负责模型/对比、CF 标签、仿真测评。历史基线 0–1 为 9/100，0–9 为 40/500。/ Lead owns versioning, baseline, native windows, integration and execution. Delegates cover model/comparison, labels and evaluation. Historical FS is 9/100 or 40/500.
- 以原始轨迹窗口与定位清单实际校验数为准。核对样本、分组、标签与输入哈希后编码。每组检查步 64 保存，128、512、1024 节点按 100、100、500 回合对比。逐次核对真实更新、读回、视频与回合键。/ Verify release, manifests, split, labels and identities before encoding. Save at 64, compare 100/100/500 episodes at 128/512/1024. Audit update and checkpoint evidence, videos and paired keys.
- 设备相关配置、入口及原始记录留在 Git 外。禁止重复启动，恢复前核对实际进程、已完成回合、训练身份与完整状态。/ Machine-specific launch records remain outside Git. Check active jobs, completed episodes and full resume state before any restart.

- 2026-12-15 · 训练及评测入口在 `19ac166` 引入，实际训练和首组测评使用 `9358947`，HPC 集成测试 43/43 通过。定位标签派生脚本在独立目录运行，输入和输出哈希保存在实验记录中。最终 180 查询、17 训练场景组、9 留出组。输入根 `data/lds_fine_train_1215/`，产物根 `runs/lds-BC-1215/`。/ Training and evaluation entry points introduced at `19ac166`. The actual initial training and evaluation checkout is `9358947`. All 43 initial and 3 additional HPC tests passed. The separately staged label finalizer produced 180 queries (17 training, 9 held-out scene groups). Input and output identities are archived with the run.

- 2026-12-15 18:23 UTC · [128 步证据](../../results/lds_bc_1215/update_0128.json)。两组 128/1024 已配对通过。B 自 128 步恢复时同输入损失一致，继续训练，随后 C 恢复。双卡 A40 正在评估 128 步版本，首对 Object 任务 1 初态 0 的指令、BDDL、状态和协议一致。两段视频各 280 步 + 终态，FS 均为 0。等全部 100 回合后再解读。下次先检查 `runs/lds-BC-1215/` 下的失败标记、最新更新和 `eval/` 的覆盖，勿重复启动。/ Matched 128-step gate passed. B resumed at 128 with equal probe loss and C is queued to resume next. Two A40 workers are evaluating the 128-step adapters. The first Object task 1, initial state 0 pair matched on prompt, BDDL, state and protocol, with two decodable 281-frame videos and neither goal achieved. Await complete episode panels. Inspect failure markers, latest updates and evaluation coverage before any new launch.

## 2026-12-08 历史工程验证 / Historical feasibility

- **结论 / Outcome：PASS，50/50**（2026-12-08，America/Toronto）。更新日志唯一连续1–50，均含原视频、原动作与独立定位损失；不是50个微批次、episode或独立训练seed。原动作损失到视频LoRA梯度非零且有限，LoRA/定位头每步改变，冻结参数grad/version检查通过，无OOM/NaN/Inf。/ Exactly 50 complete optimizer updates passed; engineering feasibility, not 50 independent experiments or evidence of behavioral improvement.
- **本轮边界 / Scope**：用户已授权主Agent组织子Agent实施至50次；现已完成并结束GPU运行，不扩到100次、不启动正式训练/评测、不合并main。用户选择关键节点先解释选择/结果，再在已授权范围内自主推进；改变路线或扩大运行范围再讨论。/ The authorized 50-update gate is complete. No further GPU task, main merge or efficacy experiment is started. Explain key choices/results and continue within existing authority; discuss material scope changes.
- **版本与目录 / Source and locations**：训练两个attempt固定源码`7ece5eb9ae6799a64d49a62b0a9c95389f03ab2a`、工作区干净；活动分支`experiment/lds-a800`。HPC项目`~/project/fastwam-instruction-following`，Mac位置与SSH细节仅在忽略的`.agents/local.json`。本计划/轻量结果随后提交同步，不改变实验源码身份；当前记录版本查询HEAD。旧`~/fastwam_work`未搬动。/ Both attempts used the same clean source commit. Later record commits do not change experimental provenance; the old deployment remains intact.
- **实际设置 / Settings**：单卡A800-SXM4-80GB，torch2.7.1+cu128，BF16基础/FP32适配参数，microbatch1、累积1、rank4，视频self/cross qkvo LoRA，层4/14/24粗token定位头，λ.25固定、区域权重.50/.45/.05，无λ预热。冻结视频/动作基础、proprio、VAE/text；顺序反向原损失与定位损失后统一更新。可训练5,907,459参数。/ BF16 base with FP32 rank-4 adapters and coarse localization heads; original and localization gradients accumulate into each update. This is a FastWAM feasibility adaptation, not an exact fine-subcell LDS reproduction.
- **数据与几何 / Data and geometry**：原始LIBERO Object episode0一个真实32动作/9视频帧窗口，HF revision `ee018b997c430bb12b5bf3c892d744798c5a2f91`；同一真实init0/settle30场景2条换目标定位查询，仅分割定位标签、无动作/未来视频真值。50次复用该开发数据，不声称留出泛化。RGB224×448经VAE38得到latent14×28，DiT patch2后token7×14，左主相机7×7；旧静态网格假设在首次更新前修复，保留v1准备证据。/ One real native window plus two independent simulator localization queries were reused for development feasibility. Actual geometry was verified before any update. No counterfactual action demonstrations were introduced.
- **实测资源 / Measurements**：峰值allocated 13,492,629,504 bytes（12.57GiB），reserved 13,847,494,656 bytes（12.90GiB）；剔除各attempt预热后47次完整更新均值1.0356s。50次更新计算约53.75s；两attempt合计wall约164.87s，后者包含模型初始化、保存和恢复检查（不含数据准备/预编码）。原gpu-load-monitor保留，计时受既有并发负载影响。/ Peak memory and 47 steady updates were measured under the preserved concurrent monitor workload; timing is not an exclusive-card benchmark.
- **保存恢复 / Recovery：PASS**：attempt_001更新1次后保存，attempt_002严格核对数据/基础权重身份、重载adapter/optimizer/scheduler/Python+NumPy+CPU+CUDA RNG、相同输入loss一致后接续2–50。最终486份optimizer state均step50、scheduler.last_epoch50、checkpoint.next_step50，参数有限。仅同节点循环验证，跨节点恢复NOT_RUN。/ Full same-node save/reload/continue passed; cross-node recovery is not established.
- **产物 / Artifacts**：[汇总](../../results/lds_a800_feasibility/summary.json)、[50步记录](../../results/lds_a800_feasibility/updates.csv)、[方法与运行说明](../../docs/lds_a800_zh.md) / [English](../../docs/lds_a800.md)。HPC最终状态`runs/lds-a800-50/attempt_002/step_0050.pt`，SHA256 `bd19ded301dc5a74474e612ea8d910001f51ef411e4212a63192cb15f4a30116`。原始日志/命令/解析配置在`runs/lds-a800-50/attempt_*/`与`.agents/runs/lds-a800-50/`，小日志已回收Mac；模型状态/数据留HPC、不入Git。/ Lightweight evidence is shared; heavy checkpoints/data remain on HPC.
- **验证与限制 / Validation and limits**：HPC模型4项、数据3项、runner4项及既有维护4项测试已通过（完整14项通过后新增几何回归单独通过）；Mac缺torch/numpy，相应测试SKIP，不冒充PASS。主AgentCPU读回最终state及独立子Agent审计均PASS。未评测CF/普通LIBERO，研究结论INCONCLUSIVE；损失趋势仅属重复小样本诊断。/ CPU and runtime evidence establishes training correctness for this scope, not improved instruction following.
## 范围与来源 / Scope and sources

需求见 [SPEC](../../docs/SPEC_zh.md) / [English](../../docs/SPEC.md)，既有维护规则见 [workflow](../../docs/workflow_zh.md) / [English](../../docs/workflow.md)，源代码归属和保存恢复限制见 DESIGN。阅读入口为仓库 AGENTS → README/SPEC → 本文件 §0。已有许可、历史、用户修改、无新增反事实动作示范等约束继续有效。

The existing specification, workflow, license, history and user work remain protected. Counterfactual localization queries may carry target labels, but cannot reuse the original trajectory as a correct action label for a changed instruction.

用户提供的 V2 仅复用 LDS 的 L1–L6 与评估定义；其 TF-CAG 路线、旧资源描述和旧行动顺序不构成当前任务。实测硬件为 A800 80GB。只从新实验记录配置，不为本任务追查旧日志/视频或强制重跑历史基线。L4/L5 用新协议比较，无须先复原全部历史实验。

Use the V2 LDS milestones and evaluation definitions, with TF-CAG removed and hardware corrected to the measured 80GB card. Record provenance for new experiments; do not make recovery of deleted historical artifacts a prerequisite. L4/L5 require comparable new protocols rather than a historical rerun.

## 节点、入口与验收 / Milestones and acceptance

### N1 — L1/L2 最小就绪 / Minimal data and wiring readiness — PASS (small development set)

- 在新工作根核对实际 checkout 与版本，选定起始权重和动作归一化统计、记录可恢复源码与文件身份。独立入口 `scripts/instruction_following/train_lds.py` 已真实验证，命令和解析配置在各attempt原始记录；不直接运行旧训练task（默认batch_size16且会全解冻）。/ The opt-in LDS runner has been executed; exact commands and resolved configurations live in the attempt records. Do not launch the legacy full-unfreezing task unchanged.
- 追踪少量原始轨迹与定位查询：图像、指令、目标和候选区域均可追溯，本次只定义development-feasibility小集，正式训练/开发/最终测试划分留待L4前完成。换指令无动作真值时只算定位损失。核对主相机缩放、裁剪、拼接与 token 网格，并保存叠图。/ Trace real trajectory/localization samples; this gate uses development-only data and does not establish final experiment splits. Changed instructions without matching demonstrations receive localization loss only. Verify image/token correspondence with overlays.
- 明确视频/动作 Flow Matching 加定位损失的接线，定位头读出层、LoRA 范围、λ、学习率和累积次数；不把建议值伪装成已采用配置。完成证据为样例清单、叠图、调用/梯度路径与解析配置。GPU验证已按2026-12-08用户明确授权执行到50次。/ Freeze the actual loss path, adaptation scope and configuration. Evidence: sample manifest, alignment overlays, traced gradient path and resolved config. Do not substitute an unverified command for the recorded run entry.

### N2 — L3 的一次完整更新 / One full update — PASS

候选起点是 BF16、微批次1、梯度累积/重计算，预计算冻结文本与必要的 VAE 特征；按实际实现确定配置。冻结动作 expert 参数不等于 no_grad；原动作损失须经过动作计算传回视频 LoRA，不得 detach 或永久缓存可训练视频表示。每次完整更新同时含原视频、动作和定位损失，顺序反向可累积到同一次 optimizer.step。单独隔离原动作损失，证明它对视频 LoRA 的梯度非零且有限，避免总损失中的定位梯度掩盖动作分支断路；再证明完整更新的参数确实改变，冻结模块保持冻结；检查一次完整状态保存、重载及接续更新。

Candidate settings are BF16, microbatch one, accumulation and checkpointing, with frozen text/VAE preprocessing where applicable. Preserve the action-loss gradient to video LoRA. One optimizer update must include original video/action and localization losses. Isolate the original action loss and prove its finite, nonzero gradient into video LoRA so localization gradients cannot mask a disconnected action path; then prove full-update parameter changes; verify saved training state and resumed updating separately from loading weights.

### N3 — L3 的 50–100 次连续更新 / 50–100 consecutive updates — PASS (50/50 authorized)

按 optimizer 真正更新计数，不按微批次数；本轮已完成50次，不扩大到100次；扩展由后续明确运行范围决定。通过标准：无 OOM/NaN/Inf；三类损失均参与、LoRA 梯度及参数更新有效；保存、重载并继续更新成功。报告全过程峰值显存、剔除初始化/编译预热后的稳定完整更新平均耗时、累积次数、损失趋势、额外保存/评测开销及并发负载。50–100 次不要求基准提升，不能用只训头、只前向或只定位替代。

Count actual optimizer updates. Start with 50; any extension to 100 follows the later authorized run scope. Report full-run peak memory, steady complete-update timing excluding initialization/compile warmup, accumulation, loss trends and checkpoint/reload evidence. Engineering feasibility is separate from behavioral improvement.

运行前已在协议固定诊断900秒/最多3次、正式attempt7200秒及停止条件；实际只用2个成功attempt完成1+49步。OOM、非有限梯度/损失、错误梯度路径或标签错位时停止并保留失败证据，不自动重试长任务。完整状态与仅权重加载分别报告；跨节点恢复只有真实完成循环后才可 PASS。独立试次不覆盖旧输出。

Freeze runtime/attempt bounds before launch rather than inventing them here. Stop on invalid gradients/losses, OOM or alignment failures and preserve evidence. Do not claim cross-node recovery from same-node reload. Keep attempts and outputs distinct.

### N4 — L4/L5 后续效果验证 / Subsequent efficacy evaluation — NOT_RUN

仅在 L3 实测后定预算。A 原模型、B 原损失续训、C 原损失+LDS；B/C 从同一初始权重重新开始，不沿用 L3 试跑结果。匹配更新范围、次数、原数据暴露量和优化设置，披露定位额外计算。锁定配置后评估 CF 的 FG/FS/BG/BS 和普通 LIBERO 能力；开发/最终测试分开，不把 episode 当训练 seed。L6 扩展与 Astra 均后置。

Budget after L3 measurements. Restart B/C from the same original checkpoint; match update scope, count and original-data exposure, and disclose LDS cost. Lock configurations before final evaluation, measure instruction following and retained LIBERO ability, and separate development from final testing. L6/Astra remain later work.
