# FastWAM Instruction Following

2026-12-15 · [Phase one LIBERO-CF comparison](docs/lds_a800.md) authorized. Follow the [active plan](.agents/plans/PLAN.md) for status.

[English](README.md) | [简体中文](README_zh.md)

A personal research project based on [Fast-WAM](https://github.com/yuantianyuan01/FastWAM), studying how language instructions control robot actions. The current evidence base is LIBERO / LIBERO-CF; other benchmarks may be added as needed. Astra integration is planned after a reliable policy interface and comparable evaluation are available.

Maintenance uses explicit task handoffs and local commits within the authorized scope; see [workflow](docs/workflow.md). Run/attempt records are manual; HPC connection, CF execution and cross-node recovery require separate verification. No background monitoring is configured.

Current route: **LDS adaptation → 50–100 full optimizer updates on one A800 → controlled efficacy evaluation**. TF-CAG is excluded. Read [the single active plan](.agents/plans/PLAN.md) for current state and gates. Source and lightweight records synchronize through GitHub; datasets, weights and private machine settings remain outside Git. Initialization does not launch training.

The 2026-12-08 engineering gate passed: 50 complete LDS-adaptation updates on A800, including same-node save/reload/continue. See [results and limits](docs/lds_a800.md). Instruction-following or benchmark gains have not been established.

## Goals and current evidence

- Improve instruction following without constructing counterfactual training demonstrations. Counterfactual **evaluation** remains part of the protocol.
- Historical ordinary LIBERO reproduction: **388/400 (97.0%)**, from the prior report.
- Historical LIBERO-CF: **40/500 faithful successes (8.0%)**; designated old-target success **226/500 (45.2%)**.
- These runs differ in tasks and environment. Their difference is not a controlled estimate of a language-only effect. Spatial task 14/15 prompt provenance remains unresolved.
- This repository currently adds project documentation, historical evidence indexing and offline audit tools. No improved model or Astra integration has been implemented or validated here.

The authoritative numbers and provenance are in the [experiment index](results/experiment_index.csv) and [research log](docs/research_log.md).

## Start here

| Need | Entry |
| --- | --- |
| Install, prepare weights, train, evaluate ordinary LIBERO | [Usage](docs/usage.md) |
| Research scope and acceptance | [Specification](docs/SPEC.md) |
| Code ownership and interface design | [Design](docs/DESIGN.md) |
| Stages and confirmed milestones | [Roadmap](docs/ROADMAP.md) |
| Record and maintain work | [Workflow](docs/workflow.md) |
| Dependencies, licenses and cleanup rationale | [Sources](docs/SOURCES.md) |
| Instructions for coding agents | [AGENTS.md](AGENTS.md) |

```bash
# Offline repository checks; Python standard library only. No GPU work.
python3 scripts/instruction_following/check_project.py
```

## Repository layout

```text
src/fastwam/                    # Upstream core; research modifications stay near implementation
configs/                       # Hydra model, data and task configurations
scripts/                       # Training tools; instruction_following/ contains our audit tools
experiments/libero/            # Ordinary LIBERO evaluation, not the external CF adapter
results/                       # Small tracked historical metrics and experiment index
docs/                          # Paired English / Simplified Chinese documentation
.agents/plans/PLAN.md           # Single shared active plan, tracked by Git
```

## Versioning and attribution

`main` is the usable project line; `chore/project-setup` is temporary setup work. Future method branches such as `experiment/lds-a800` are created when work starts, evaluated separately, and merged only after review. No dedicated permanent upstream branch is needed.

`upstream/main` and `upstream-base-7faa711` identify the imported upstream source. The tag is **not** a validated experimental baseline. See [source provenance](docs/SOURCES.md). Original Git history and [MIT license](LICENSE) are retained. Fast-WAM authors: Tianyuan Yuan, Zibin Dong, Yicheng Liu and Hang Zhao; [paper](https://arxiv.org/abs/2603.16666). New research work must be attributed separately from upstream capabilities.
