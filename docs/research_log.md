# Research log

[简体中文](research_log_zh.md) · [Experiment index](../results/experiment_index.csv)

## Historical LIBERO reproduction — E001

The prior report records 388 successes / 400 trials (97.0%) over 40 tasks. It is report-level evidence only in this repository; original code and checkpoint hashes have not been recovered. Do not interpret it as a validation of this checkout.

## 2026-11-28 to 2026-11-29 — LIBERO-CF, E002

50 tasks × 10 trials = 500 accepted episodes. From archived per-condition flags: FG 122/500 (24.4%), FS 40/500 (8.0%), BG 357/500 (71.4%), BS 226/500 (45.2%). Suite details are in [suite metrics](../results/libero_cf_baseline/suite_metrics.json); task details in [task metrics](../results/libero_cf_baseline/per_task_metrics.csv).

Object FS is 0/100 while designated old-target success is 71/100. Long task 7 touches the bowl 10/10 yet succeeds at the top drawer 9/10 and the requested middle drawer 0/10. These observations are consistent with old-task bias; they do not establish an internal causal mechanism or isolate language comprehension from perception/execution.

Caveats: Spatial 14/15 recorded filename-derived instructions differ from the archived BDDL language; verify actual encoder input and cache identity. Long task 9 monitors bowl placement and stove activation separately; a single condition does not prove a compound goal. Top-level any-condition success is 279/500, not faithful success. Episode-weighted FS is 8.0%, suite-macro FS is 6.75%. The early interrupted Object run (5 episodes) is excluded; OOD comprises 55+95 nonduplicate episodes.

The prior raw-record audit checked JSON/MP4 presence and logs, not all video semantics. The current setup reruns only flag aggregation. Missing historical provenance remains UNKNOWN.

## 2026-12-01 — Interpretation and next decision

The user's supervisor requested improving instruction following without constructing counterfactual training data, with VPP2 / GR00T2 and further papers as reading candidates. The user's longer-term goal is Astra integration and a clear internship project narrative. No method is selected or claimed effective yet. First resolve the measurement/input uncertainties in M1 of [ROADMAP](ROADMAP.md); write the hypothesis and common conditions before method experiments.

## 2026-12-15 · First matched training milestone

The [128-step audit](../results/lds_bc_1215/update_0128.json) covers 128 optimizer updates per arm at `9358947`. Both arms match on initial LoRA weights, native window indices and native loss noise seeds. Checkpoint readbacks passed at 64 and 128, action gradients reached LoRA, and the frozen parameter audit passed. C uses three 16×3072 weight matrices. Steps 1 and 63 had zero video weight in both arms. Replaying the native scheduler with the recorded seeds yielded timestep 1000, with the action branch still active. Excluding two warm-up steps per arm, B and C took 1.63 and 2.16 seconds per update on an A800 shared with another service. This verifies the training path. The effect on instruction following remains open.
