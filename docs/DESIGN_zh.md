# 设计与代码归属

[English](DESIGN.md) · [需求规范](SPEC_zh.md)

## 已有实现

保留 `src/fastwam/`、模型变体及两套 LeRobot 数据实现；删除它们需要另做依赖和实验检查。保留 LIBERO 配置和训练工具。新方法优先通过 Hydra 配置控制，并修改负责该行为的实现，不另建平行的 `*_new.py`。有真实配置后再建研究专用配置目录。

现有普通 LIBERO 数据流：`run_libero_manager.py` → 持久 GPU worker → `eval_libero_single.py` → 环境执行 → 新观察与判分。此前 CF 实验使用外部适配服务及 `run_cf.sh`，当前 checkout 中没有这些实现；导入结果不等于已接入 CF。

## 后续接口设计，尚未实现集成

后续流程：环境观察和精确指令 → 策略客户端/服务 → 动作块 → 环境执行 → 新观察与独立完成判定。接入 Astra 前明确图像布局、状态/动作单位、归一化、动作块长度、reset/缓存归属和完成/超时语义。返回动作不等于任务已经完成。

## 记录职责

实验总表负责定位实验，历史逐任务/套件文件保存计数，研究日志解释判断。ROADMAP 保存长期阶段状态，随 Git 保存的 `.agents/plans/PLAN.md` 承载 Mac、HPC 与 GitHub 共享的唯一活动待办/交接。中英文结论保持一致，数值证据不按语言重复保存。

`check_project.py` 离线检查文档链接和证据一致性。`audit_cf.py` 根据显式指定的 rollout 与 condition 路径重算历史标记；它不运行仿真、不训练、不逐视频核查，也不验证指令确实送达模型。本次整理没有实现 HPC 自动启动器、统一运行收据包装器或后台调度器。已有上游训练状态和任务跳过代码见下文；端到端恢复尚未验证。

## 已核查的保存与恢复入口

源码核查版本 `a842be2755b74681c76a6e5a69e8bc81f410998f`（离线，未执行 GPU）：

- 训练：`scripts/train.py` → `runtime.run_training` → `Wan22Trainer`。Accelerator prepare 模型/优化器/loader/调度器后，`_resume_or_load_checkpoint` 将目录交给 `load_training_state`；文件则以 optimizer=None 仅加载权重。`save_checkpoint` 分别写 `checkpoints/weights/step_*.pt` 与 Accelerator 状态目录 `checkpoints/state/step_*`，后者还写 `trainer_state.json`（global_step、epoch、batch_in_epoch）。
- `load_training_state` 调用 Accelerator.load_state，并通过 `ResumableEpochSampler` 恢复数据进度。缺少 trainer 元数据会跳过数据进度；从目录名推断步数不能证明精确恢复。保存不是已验证的事务性操作，须核查落盘完整性和运行兼容性。GPU/进程数变化影响 sampler 偏移计算。完整保存/停止/换节点/恢复验证为 NOT_RUN。
- 普通 LIBERO：`run_libero_manager.py` 建持久 worker 队列，崩溃 worker 的任务可能重新入队。`eval_libero_single._run_task_to_file` 运行全部 trials 后才用临时文件加 os.replace 写一次任务 JSON。worker 跳过和 manager 完成判断只看文件名存在，不校验 JSON 完整性、种子/配置/初态身份或请求回合数。尚无已验证的逐 episode 补缺入口。复用目录会重置队列/状态/失败记录并截断 worker 日志，不能当安全恢复方案。
- 指令流：LIBERO 任务文本 → DEFAULT_PROMPT 格式化 → model.infer_action/infer_joint → FastWAM.encode_prompt。核查的 FastWAM 动作路径编码传入文本，在本次推理内构建 video KV cache；编译函数另行保留。这不证明缺失外部 CF adapter 的文本送达与缓存身份。环境和动作 ensembler 每 episode 重置。
- 仓库缺少 `run_cf.sh` 与历史外部 CF server/adapter，实际部署源码、逐样本保存和恢复入口未验证。

维护流程采用人工 run/attempt 记录，没有增加启动器或在线作业控制。源码存在、离线检查和端到端恢复验收必须分别陈述。
