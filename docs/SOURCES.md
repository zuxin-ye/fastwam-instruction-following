# Sources, provenance and cleanup

[简体中文](SOURCES_zh.md) · [Home](../README.md)

## Upstream code

- [Fast-WAM](https://github.com/yuantianyuan01/FastWAM), imported upstream commit `7faa71108368fbb3b6885649f112af607427a2d4` (local `upstream/main` at setup); project starting merge `755ca3885d651928e8cfb947eee5b56d1fa46bb5`.
- Local tag `upstream-base-7faa711` identifies code provenance, not experimental validation. Original history is intact. The original READMEs remain accessible using `git show upstream-base-7faa711:README.md` or `README_zh.md`.
- [LICENSE](../LICENSE) and code-level notices remain unchanged. Notices remain with retained code; retired RoboTwin code and its license remain recoverable in Git history.
- [VLA-CF](https://github.com/yuffish/VLA-CF) supplies the task/condition definitions previously archived on 2026-11-29. Their original upstream commit was not captured; this repository preserves the exact reviewed snapshot rather than asserting it is current.

## Historical evidence

E001 is prior-report evidence; E002 is a per-condition reconstruction from the 2026-11-28/29 trajectories. The setup imports small existing aggregates and their condition/BDDL snapshots into [results](../results/libero_cf_baseline/suite_metrics.json). The parameterized audit is adapted from the user's previous local `output/fastwam-cf-review/audit_results.py`. It has known mapping limitations documented in [research_log](research_log.md); no runtime CF adapter is imported. Machine-specific paths live only in ignored `.agents/local.json`.

## User-supplied management reference

Reviewed the archive's AGENTS, engineering rules, SPEC/DESIGN/ROADMAP/SOURCES, research workflow, receipt/comparison implementation and its behavior tests. [Exact archive/file hashes](reference_provenance.json) identify the material; no AIRBOT code or hardware procedures were copied or executed.

Adopted: clear document ownership; one active plan; evidence-based acceptance; separated engineering/scientific status; fixed comparison conditions; retained failures; train/evaluate/plot separation; bounded artifacts; source/version tracking. Adapted: Simplified Chinese + English, Asia/Shanghai dates, LIBERO task/prompt metrics, and stdlib offline checks. Deferred: run-receipt automation and HPC orchestration until a real integrated experiment entry exists. Omitted: AIRBOT assets, PACE-specific thresholds, Docker/hardware/publishing rules and unrelated model code.

## Cleanup decisions

Root READMEs now describe this research project; upstream release announcements and RoboTwin usage instructions were removed from the project entry. Relevant LIBERO installation, weight, training and evaluation guidance is retained in [usage](usage.md). No duplicate upstream README archive is maintained.

Kept: Fast-WAM core/model variants/dataset implementations, LIBERO evaluation, configurations/training scripts, license notices and Git history. After user confirmation on 2026-12-01, removed `experiments/robotwin/`, `third_party/RoboTwin/`, `configs/sim_robotwin.yaml`, `configs/data/robotwin.yaml`, and the three `configs/task/robotwin_*` configs. Their references were exclusive to that chain; no LIBERO or shared runtime import depends on the removed vendor tree. Shared dataset preprocessing, including its three-camera layout option, remains intact for future benchmarks. The project is not permanently LIBERO-only. The broad inherited ignores for `tests/` and `results/` are replaced by targeted rules; model-weight exceptions are removed. Cleanup is based on responsibility and dependencies, never file age.
