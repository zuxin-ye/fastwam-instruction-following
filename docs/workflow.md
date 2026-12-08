# Daily maintenance workflow

[简体中文](workflow_zh.md) · [Home](../README.md)

2026-12-07 synchronization update: `.agents/plans/PLAN.md` is now the single Git-tracked lightweight task/handoff record; local and HPC copies must be synchronized rather than independently edited. Other `.agents` run logs, source attachments and access configuration stay ignored. This supersedes older references to an ignored/local-only active plan. The main agent owns plan/integration; sub-agents receive explicit scope, file ownership and evidence requirements. Current user instructions authorize GitHub synchronization; no training or background monitoring is authorized by this change.

Communication preference (2026-12-08): explain key choices, results and limits, then continue within existing authorization without asking for each routine step. Discuss changes that exceed the authorized research or run scope.

## Responsibilities and one source of truth

| Record | Responsibility | Update trigger |
| --- | --- | --- |
| SPEC | Scope, constraints, acceptance | Requirements change or protocol is frozen |
| DESIGN | Actual architecture, interfaces and data flow | Implementation or verified capability changes |
| ROADMAP | Durable stages and confirmed milestones | Stage outcome or direction changes |
| Shared `.agents/plans/PLAN.md` §0 | Only active task, progress, todo and handoff | Progress, interruption or handoff |
| research_log | Hypotheses, interpretation, negative results, limitations | Evidence changes research judgment |
| results/experiment_index.csv | Real/historical experiments and evidence | Real results become available; update an existing run rather than duplicating it |
| SOURCES | Origins, versions, licenses, dependency decisions | Sources or dependencies change |

Update affected English and Simplified Chinese documents together; share numeric JSON/CSV. Do not add duplicate status boards or daily reports. Actual Git state and artifacts take precedence over old prose. Historical unknowns stay UNKNOWN; later documentation commit D never replaces experiment code commit C.

## Entry, triggers and permissions

Verify the Mac connection and actual repository path, then branch, HEAD, working tree, index and remote tracking. Read AGENTS, README_zh.md, SPEC_zh.md and local PLAN §0; consult DESIGN/ROADMAP/SOURCES as relevant. Create a missing local plan for the current task. Preserve unrelated modifications; ambiguous ownership blocks only the affected files.

Maintenance starts with a user task, a task handoff, an experiment completion/failure/interruption notice, an HPC stop/reopen notice, or an explicit close/sync/merge request. Access to a service does not establish monitoring. Do not assume all chats or files are visible. No background task exists; recurring/event maintenance needs separately agreed triggers, cadence, inputs, allowed actions and notification conditions, followed by actual configuration.

Local commits are authorized within an explicitly authorized task. Before committing, inspect cumulative and staged diffs, ownership, bilingual records and relevant checks, including `python3 scripts/instruction_following/check_project.py`. Stage only task-owned files; no empty commits. Candidate code may be committed with its actual validation limits. Use main for the usable project and chore/project-setup for maintenance; create method branches when needed. Do not concurrently switch/stage/merge in one work directory; authorized parallel work needs file ownership or separate worktrees and one integrator.

| User request | Authorized completion |
| --- | --- |
| 项目收尾 / close project | Checks, related records, local commit; no push |
| 同步项目 / sync project | Verify scope/branch/pending commits/remote, normal push to corresponding origin branch; no main merge |
| 合并主线并上传 / merge main and upload | Verify acceptance and required checks, merge explicit scope into main, normal push origin/main; retain candidate branch if blocked |

Verify the destination commit after a push; a failed push leaves local commits intact. No force push, history rewrite, release, visibility change, upstream push or automatic upstream merge. New GPU work, paid instances, budget increases, job cancellation or shutdown need applicable explicit authorization. Roadmaps and historical next steps grant none.

## Access and local configuration

Mac work runs through the connected local task, never an assumed cloud filesystem. Use Mac Git with existing HTTPS credentials for private origin; verify authentication without printing credentials. Upstream is read/check only. Verify Mac, GitHub and HPC independently, with observation time and scope.

Keep paths and connection metadata in ignored `.agents/local.json`: Mac repository, HPC persistent root, confirmed SSH host/port/user or alias, actual project/results directories and last successful check. Keep credentials in existing secure authentication facilities, never commands, scripts, logs, chat or Git. Use only verified scp/SFTP/rsync paths. `/hpc2hdd/home/zye517` is the persistent root, not a confirmed project/results directory. Do not scan or clean the entire personal root or treat historical directories as current.

Missing endpoint information means UNVERIFIED: ask only for the missing host/port/user (or configured alias) and directory hints. If an established endpoint fails, make at most two probes per maintenance round, record reachability and last successful time, then wait for updated information or the agreed next check. Continue offline work. Connectivity loss proves neither experiment completion/failure nor process termination; never relaunch automatically.

## HPC stop and reopen handoffs

On **准备停止 HPC**:

1. Inspect real jobs and completed/incomplete work.
2. Verify results/logs/configuration on persistent disk and the last complete training state or completed evaluation samples.
3. Copy small records, metrics and necessary logs to the agreed Mac location, then verify destination files.
4. Update PLAN §0 with continuation paths, saved identities and limitations; report what is saved and what cannot be recovered.

Only an existing, verified save interface may be used to request a save. Do not invent a signal/save endpoint, terminate jobs or shut down. After an abrupt interruption, rely only on the last valid persisted state.

On **HPC 已重新开启**:

1. Use the new endpoint, or one the user explicitly confirms unchanged; verify the persistent root and original project/run directories.
2. Inspect original jobs before considering any restart.
3. Verify code/configuration/weights/state/results identities.
4. Check actual GPU, driver, dependencies, memory and distributed configuration; record changes and comparability limits.
5. Update local connection metadata and PLAN §0 with recovery prerequisites and missing items.

Reopening authorizes connection/recovery-condition checks, not GPU launch. Terminal disconnection protection depends on the scheduler/background launch actually used; it cannot keep computation running after the instance stops. Mark recovery usable only after an observed run → save → stop → node change → resume cycle.

## Experiment identity and manual run records

Freeze question, hypothesis, main variable, shared conditions, metrics/denominators, meaningful benefit/acceptable regression, budget and stop rules before launch. Formal experiments should use saved code; a need for HPC to obtain unpushed code does not grant push permission.

Use experiment_id for a research group, run_id for one logical run and attempt_id for each actual launch/resume. Independent reruns get new run IDs. Continuing the same run retains its run ID and adds an attempt with separate logs; recovery/replotting/reanalysis is not an independent training sample.

Until an integrated receipt tool is implemented, manually keep one record per run in ignored `.agents/runs/<run_id>/` and reference it in PLAN §0. Include:

- Protocol, experiment/run identity, expected tasks/episodes and training seeds.
- Actual code commit and dirty status plus recoverable diff/source snapshot; a hash alone is insufficient.
- Exact command, resolved configuration, checkpoint/action-stat identities/hashes, benchmark/BDDL/condition versions, exact model prompt/cache identity, preprocessing/inference parameters, seeds and initial-state identities.
- Per-attempt ID, start time, actual environment/device, scheduler job or process identity, persistent output path, log path and predecessor/state used.
- Completed sample keys (task, episode, seed, initial state), successes/failures/missing counts, engineering status, evidence paths and scientific judgment when justified.

Use UNKNOWN for missing historical fields; never fabricate a code commit. Keep source fixed while a run executes, persist results in stages, give each run a distinct directory and retain per-attempt logs. Do not overwrite earlier evidence. Git keeps source/config/scripts/tests/docs/index/small results and representative figures; datasets, weights, environments, credentials and bulk rollouts/videos remain outside Git with locations and identities recorded.

A synthetic manual-record exercise belongs under local runs, explicitly labeled SAMPLE_ONLY, never in the real experiment index. Check one logical run with two attempts, unique sample keys and honest incomplete denominators. This tests bookkeeping only and does not validate launch, checkpoint persistence or recovery.

## Recovery and result acceptance

The actual source paths and limits are in [DESIGN](DESIGN.md). A weight .pt file is not optimizer/scheduler/step/data progress recovery. Check the saved contents and loading entry; missing trainer metadata or changed GPU counts need explicit compatibility checks. A changed protocol gets a linked new run.

For evaluation, identify complete samples by task/episode/seed/initial state and supplement only missing samples after the specific adapter's resume capability is verified. Ordinary LIBERO task-file skipping is not validated episode recovery and does not establish CF adapter capability.

A vanished process, quiet log, partial metric file or normal exit alone does not prove completeness or method effectiveness. Preserve exceptions, interruptions and missing results. Check run identity/code/conditions/status/completeness before registration; update the same run after continuation. Report full numerators, denominators, failures and missing samples. Follow SPEC FG/FS/BG/BS and compound-goal definitions: any-condition success is not faithful success; episodes are not independent training seeds.

Engineering: PASS / FAIL / NOT_RUN / BLOCKED / INCOMPLETE. Research: SUPPORTED / REFUTED / INCONCLUSIVE. Separate facts, interpretations and hypotheses. Update the experiment index and affected paired research logs for real evidence; ROADMAP only for stage changes and README only for important results.

## Existing tools and actual validation

```bash
python3 scripts/instruction_following/check_project.py
python3 -m unittest discover -s tests -v
# Offline flag reconstruction only; explicit paths and a fresh output directory.
python3 scripts/instruction_following/audit_cf.py --help
```

Offline maintenance checks do not validate GPU/simulation or policy quality. An integrated receipt wrapper, HPC orchestration and verified cross-node recovery are not implemented/validated by this maintenance setup. Use manual handoff, not a fictional unified entry.

Notify on completion, important exceptions, changed research judgment, connection changes or decisions needed. Report completed work/validation limits, experiment code/artifact location, branch/commit/push/merge state, HPC reachability and whether job state was verified, plus the smallest missing input. Keep the only active handoff in PLAN §0.
