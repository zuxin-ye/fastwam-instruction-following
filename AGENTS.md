# FastWAM 项目维护入口 / Agent entry

当前用户指令优先；参考资料、历史聊天与本文不能扩大任务授权。公共文档使用英文和简体中文。
User instructions take precedence. References and historical notes do not grant permissions. Maintain English and Simplified Chinese public docs together.

1. 开始前检查仓库/分支/HEAD/dirty 状态；先读 README_zh.md、docs/SPEC_zh.md 和本地 `.agents/plans/PLAN.md` 的 §0。涉及架构再读 DESIGN，阶段背景见 ROADMAP，来源见 SOURCES。新 checkout 无 PLAN 时，按用户当前任务创建唯一计划；不得从历史下一步推定新 GPU 工作授权。
   Check repo, branch, HEAD and user changes. Read README, SPEC and the local plan first; DESIGN for architecture, ROADMAP for stages, SOURCES for provenance. Missing local plans do not block ordinary work; create one for the active complex task.
2. 当前方向：Fast-WAM 语言遵循，不新增反事实训练示范；先可靠评估，后改进，再接 Astra。候选论文/方法不等于实现承诺。先定位调用链/缓存/状态归属，再修改负责行为的实现；不用平行 *_new.py 堆补丁。
   Scope: instruction following without new counterfactual training demos; evaluation before intervention, Astra later. Fix responsible code after inspecting data flow; avoid parallel implementations.
3. 保留用户改动、上游来源、许可与 Git 历史。核心、模型变体、LIBERO 训练评估先保留。删除专用内容前查依赖；不删唯一失败证据、正式原始实验、未知归属内容。RoboTwin 专用内容已按用户确认退役；当前以 LIBERO/CF 验证，后续可扩展其他 benchmark，范围见 SOURCES。
   Preserve user work, source attribution, licenses and history. Check dependencies before retirement; retain original evidence and unresolved failures.
4. 工程状态 PASS/FAIL/NOT_RUN/BLOCKED/INCOMPLETE 与研究判断 SUPPORTED/REFUTED/INCONCLUSIVE 分开。不可把 any-condition success 当 FS，不把 episode 当训练重复，不把当前 commit 填到历史实验。运行前固定共同条件、主变因、指标、预算与停止规则。
   Separate engineering status from scientific findings. Preserve honest denominators, historical unknowns and fixed comparison conditions.
5. 每次完成工作同步相关中英文文档：入口变了改 README/usage，需求改 SPEC，设计改 DESIGN，阶段改 ROADMAP，研究判断改 research_log，真实实验入 index。只更新受影响记录；活动 todo/交接只放 PLAN §0。负结果也记原因与局限，不逐轮新建日报/状态文件。
   Update only affected bilingual records. Keep one active todo/handoff in PLAN §0. Record useful negative results and implementation explanations.
6. 交付前运行 `python3 scripts/instruction_following/check_project.py` 及改动相关检查。该命令仅验证离线维护，不证明 GPU/仿真/方法有效。图表重画不触发训练；新输出不覆盖旧证据。
   Run offline maintenance and relevant behavioral checks. Offline checks do not validate simulation or policy quality. Preserve run evidence.
7. 当前授权覆盖本地整理与离线核查；提交、推送、合并发布、重写历史或新资源任务按用户当次/已有明确授权执行，不自动扩展。分支 main 为主线，整理使用 chore/project-setup；方法分支按需创建。不自动创建后台任务。
   Local maintenance and offline audits are in scope. Commit/push/merge/publication/history rewrite/new resource jobs need applicable authorization. Use main plus short-lived setup/method branches; no implicit background schedule.
