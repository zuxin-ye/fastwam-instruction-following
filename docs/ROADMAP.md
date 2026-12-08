# Roadmap and confirmed milestones

[简体中文](ROADMAP_zh.md) · [Research log](research_log.md)

Dates use Asia/Shanghai. Stages are research dependencies, not automatically authorized GPU jobs.

| Stage | Status on 2026-12-01 | Exit evidence |
| --- | --- | --- |
| M0: historical baseline inventory | RECORDED_WITH_CAVEATS | E001 report and E002 counts indexed; original commits/checkpoint hashes still unknown |
| M1: evaluation protocol and input audit | NEXT | Resolve Spatial 14/15; recover deployed CF adapter; freeze inputs, caches, versions, conditions and paired initial states |
| M2: language-use diagnosis | NOT_RUN | Original / paraphrased / changed-target instructions under paired conditions; empty/shuffled language only as labeled diagnostics |
| M3: one bounded method comparison | NOT_RUN | Read VPP2 / GR00T2 and supervisor papers; choose a falsifiable intervention without new counterfactual training demos; measure FS and retained execution |
| M4: broader validation | NOT_RUN | After protocol freeze, consider 50 trials/task and held-out tasks; report uncertainty and negative results |
| M5: Astra integration | NOT_RUN | Validated policy contract and closed-loop checks; isolated retry-budget accounting |

## 2026-12-08 — LDS / A800 50-update feasibility passed

Fifty complete updates and same-node save/reload/continue passed; efficacy remains INCONCLUSIVE. See [evidence and limits](lds_a800.md), with the [single plan](../.agents/plans/PLAN.md) as the active handoff. This gate ends the run; L4 is not automatically started.

## 2026-12-07 — LDS / A800 initialization

Current mainline: V2 LDS L1–L3; TF-CAG and its combinations are excluded. [The shared active plan](../.agents/plans/PLAN.md) is the only task/handoff record and is now tracked for GitHub/HPC synchronization. N1 data and wiring readiness → N2 one complete optimizer update → N3 50–100 updates → L4/L5 controlled efficacy tests. These are future milestones, not training authority for this initialization turn. Hardware is verified as one A800 80GB. The 2026-12-01 table above is dated history, not current task selection; historical metadata recovery is not a prerequisite for recording new experiments.

## 2026-12-01 — Project maintenance setup

Established paired project documentation, an experiment index, archived small CF evidence, a parameterized offline audit and maintenance checks. Replaced upstream release announcements with a project-specific entry; extracted relevant upstream usage instructions. Removed the user-approved RoboTwin-exclusive chain after dependency inspection; shared core, license notices and commit history remain intact. The initial setup is preserved in commit `a842be2`; current branch/access/handoff state belongs in local PLAN §0. Validation: offline project checks and four integrity failure tests PASS; all three regenerated CF files match the archived files byte-for-byte (500 episodes). Existing-output refusal and ignore rules PASS. Core/LIBERO source was unchanged during that setup; Python syntax and `git diff --check` PASS. GPU/simulator and model improvement NOT_RUN. This is project infrastructure, not a model-quality improvement.
