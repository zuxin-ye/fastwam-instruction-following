# FastWAM 项目维护入口 / Agent entry

当前用户指令优先；历史、路线图和候选方法不扩大授权。公共文档同步英文和简体中文。
User instructions take precedence; history, roadmaps and candidates grant no additional authorization. Maintain paired English/Simplified Chinese public docs.

2026-12-07 当前任务：V2 的 LDS 主线，排除 TF-CAG；先完成初始化，随后目标为 A800 上50–100次完整更新。HPC 工作根 `~/project/fastwam-instruction-following`，旧 `~/fastwam_work` 保留。`.agents/plans/PLAN.md` 现作为唯一共享活动计划随 Git 保存；Mac/HPC 是同一文件的同步副本，不独立维护两套待办。主 Agent 统一整合，子 Agent 按明确范围只读核查或独占文件实施。当前指令已授权项目记录同步 GitHub，原始附件、连接配置、数据/权重仍不入 Git。
Current task: the V2 LDS route without TF-CAG, initialization first and 50–100 full A800 updates later. Keep the old deployment. Track the single active PLAN through Git; Mac/HPC hold synchronized copies. The main agent owns integration and scoped delegation. GitHub synchronization is now authorized; raw attachments, connection settings, data and weights stay outside Git.

1. 先验证 Mac 与实际仓库路径，再核对分支、HEAD、工作区、暂存区及远程跟踪；读 README_zh.md、docs/SPEC_zh.md 与本地 `.agents/plans/PLAN.md` §0。架构读 DESIGN，阶段读 ROADMAP，来源读 SOURCES。新 checkout 无 PLAN 时按当前任务创建唯一计划。
   Verify Mac/path, branch, HEAD, working/index changes and remote tracking first. Read README, SPEC and local PLAN §0; consult DESIGN/ROADMAP/SOURCES as relevant. Create a missing plan for the active task.
2. 主线是先可靠评估 Fast-WAM 语言遵循，再研究不新增反事实训练示范的改进，之后接 Astra；当前用 LIBERO/CF。先定位调用链、缓存与状态归属，在负责行为处修改，不堆平行 *_new.py。
   Evaluate instruction following before intervention, without new counterfactual training demos; Astra follows later. Trace calls/cache/state ownership and fix the responsible implementation.
3. 文档职责和完整操作约定见 docs/workflow_zh.md / docs/workflow.md；唯一活动 todo/交接只放 PLAN §0。只更新受影响记录，不建重复看板或日报；共享 JSON/CSV 指标。
   Follow the existing workflow documents; PLAN §0 alone holds active tasks/handoff. Update affected bilingual records only; share numeric JSON/CSV.
4. Mac、GitHub、HPC 分别验证；HPC 优先通过 Mac SSH，入口和实际代码/结果目录仅存本地 .agents/local.json。/hpc2hdd/home/zye517 只是持久根目录，不能当作已验证项目目录。不猜入口，不扫描整个个人目录，不记录凭据。
   Verify each access channel separately. Use Mac SSH and local configuration; the persistent root is not a verified project path. Do not guess endpoints, scan the entire home or expose credentials.
5. HPC 不可达时每轮最多两次探测，记状态与最后成功核查时间，等待新入口并继续离线工作。不据此判断实验状态或重启作业。“准备停止 HPC”与“已重新开启”按 workflow 核查保存/恢复依据；不擅自保存、终止、关机或启动 GPU。
   Limit failed HPC probes to two per maintenance round. Record connectivity separately from experiment state. Apply the workflow shutdown/reopen audits without implicit save/kill/shutdown/GPU launch authority.
6. 实验先固定问题、假设、主变因、共同条件、指标、预算、停止规则。experiment_id 为研究组，run_id 为逻辑运行，attempt_id 为实际启动/恢复；独立重跑新 run_id，接续保留 run_id 并增加 attempt。保存真实 commit、dirty 差异/源码、精确命令、解析配置、权重/统计/benchmark/初态身份、设备/作业、开始时间和持久输出。
   Freeze protocol and budget before experiments. Distinguish experiment/run/attempt identity; preserve recoverable source and actual execution provenance. Keep per-attempt logs and fixed running source.
7. 区分权重加载与完整训练状态；按真实保存内容核查。普通 LIBERO 的任务跳过不能当 episode 补跑或 CF 恢复能力。只有实际验证运行—保存—停止—换节点—恢复，才能称恢复可用。
   Weight loading is not full-state recovery. Task skipping is not episode resume or CF support. Claim usable recovery only after the complete run/save/stop/node-change/resume cycle is verified.
8. 结果核对身份、完整性、分子/分母、失败/缺失；同一 run 不重复登记。工程 PASS/FAIL/NOT_RUN/BLOCKED/INCOMPLETE 与研究 SUPPORTED/REFUTED/INCONCLUSIVE 分开。遵守 SPEC 的 FG/FS/BG/BS 和复合目标；任一条件成功不算 FS，episode 不是训练 seed；历史未知保留 UNKNOWN，实验代码版本不随后续整理改变。
   Verify identity/completeness/counts; do not duplicate resumed runs. Separate engineering/research statuses, honor metric definitions and retain historical UNKNOWN provenance.
9. 保留用户改动、来源、许可、历史、核心与 LIBERO 能力；删除先查依赖。RoboTwin 专用内容已经授权退役，未来可扩展其他 benchmark。不删唯一失败证据、正式原始实验或归属不明内容。
   Preserve user work, attribution, licenses, history and evidence. Audit dependencies before removal; no cleanup of unknown-owned material or unique failures.
10. 当前明确任务范围内允许自动本地 commit；提交前核对累计 diff/暂存区/归属/双语记录并运行 `python3 scripts/instruction_following/check_project.py` 和相关检查。无改动不空提交。main 为可用主线，整理用 chore/project-setup；不并发切同一目录分支/暂存。
    Local commits are authorized within the explicit task. Inspect cumulative/index diffs and ownership; run offline maintenance and relevant checks. No empty commits; isolate parallel work if authorized.
11. “项目收尾”含本地 commit、不 push；“同步项目”正常 push origin 对应分支、不合并 main；“合并主线并上传”在必要验收完成后合并并正常 push origin/main。push 后核实远端 commit；失败保留本地提交。不 force push、不改历史、不向 upstream 推送、不自动合并上游或发布。
    These phrases grant only their stated scope. Verify remote commits after a push; preserve local commits on failure. No force push/history rewrite/upstream push/automatic upstream merge or release.
12. 仅明确任务/交接/实验或 HPC 通知触发维护；不假定可见全部聊天与文件。无后台监控，周期任务需另行明确并实际配置。Git 外保存数据/权重/环境/凭据/大量视频及 .agents/runs/；仅共享活动 .agents/plans/PLAN.md 纳入 Git。完成时报告真实验证范围、版本/产物/限制、分支/commit/push/合并状态、连接状态与最少缺失信息。
    Maintenance is notification-driven, not continuous monitoring. Keep heavy/local artifacts outside Git. Report actual evidence, limitations, version/destination and access states.
