# Daily maintenance workflow

[简体中文](workflow_zh.md) · [Home](../README.md)

## Responsibilities and one source of truth

| Record | Responsibility | Update trigger |
| --- | --- | --- |
| SPEC | Scope, constraints, acceptance | User changes requirements or an experiment protocol is frozen |
| DESIGN | Actual architecture and interface ownership | Implementation or data-flow change |
| ROADMAP | Durable stages and confirmed milestones | Stage outcome or research direction changes |
| Local `.agents/plans/PLAN.md` | Single active task, next action, handoff | Meaningful progress, interruption or handoff |
| research_log | Hypothesis, interpretation, negative results and limitations | Evidence changes a research conclusion |
| results/experiment_index.csv | Locate completed/historical evidence | A real run becomes available |
| SOURCES | Origins, versions, licenses, cleanup decisions | Dependency, evidence or source changes |

English and Simplified Chinese public prose are paired views of the same facts; update both in one change. Metrics stay in shared JSON/CSV. Do not create daily status files or duplicate todo boards. Notes should explain what changed, why, the code/data flow, checks and limits at a depth that supports learning.

## Every work session

1. Read AGENTS and the active plan; check branch, HEAD and user changes. State the concrete question and expected benefit.
2. Make the smallest sufficient change at the responsible implementation. Keep unrelated work intact; use a temporary method branch when needed.
3. Run relevant checks. Record command, environment, code identity and result. Repeated failed patches require revisiting the causal explanation.
4. Update only affected documents and their translations; preserve negative findings and remove owned, obsolete temporary artifacts. Close with what changed, how it was checked and remaining limits.

Local code/document edits and offline audits are covered by the current maintenance request. Pushing, publishing, rewriting history and launching new resource-consuming jobs require appropriate user authorization. The reference archive does not grant permissions. This setup does not commit/push changes automatically.

## Before a GPU experiment

Record the question, hypothesis, main variable, fixed conditions, metric, meaningful benefit/acceptable regression, budget and stop rules in the active plan. Save exact commands and resolved configs; identify code/dirty diff, benchmark/BDDL, checkpoint/stat hashes, actual prompt/cache identity, task/episode and training seeds, runtime/device and outcome paths. Preserve failed/incomplete runs. Never reuse a run directory or overwrite the only evidence. A hash identifies content but cannot recover uncommitted code.

Use the existing Hydra configs/logging; do not add a new tracking platform without a need. Training, evaluation and plotting must be independently invocable as these capabilities are implemented. Plotting existing records must not start training. Do not infer independent training replications from episode counts or count reanalysis as a new experiment. A receipt wrapper and HPC orchestration are **not implemented** in this setup.

## Existing commands

```bash
python3 scripts/instruction_following/check_project.py
# Explicit paths: offline flag reconstruction only. Output must be new.
python3 scripts/instruction_following/audit_cf.py --help
```

The local path registry is `.agents/local.json`; raw rollouts, videos, environments and weights stay outside Git. `.agents/plans/` and `.agents/runs/` remain local. Only small cited results enter `results/`.

## How future agent work is maintained

When you ask to continue this project, the agent reads the plan, performs the authorized task and updates affected records before handing back. This provides continuity through files. It does not mean a process remains running after the chat, that every chat automatically shares all history, or that a background schedule exists. Add a recurring automation only after its cadence, inputs and permitted actions are specified.
