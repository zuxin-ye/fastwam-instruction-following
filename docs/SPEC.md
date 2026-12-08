# Research specification

[简体中文](SPEC_zh.md) · [Home](../README.md)

## Scope

S1. Improve Fast-WAM instruction following on LIBERO / LIBERO-CF without constructing counterfactual training demonstrations. Reusing existing demonstration data, inference interventions and auxiliary objectives are candidates, not implemented results. VPP2 and GR00T2 are reading candidates from the user's supervisor; their exact versions and applicability require source review before adoption.

S2. LIBERO / LIBERO-CF are the current evidence base, not a permanent benchmark restriction; other benchmarks may be added as research needs arise. Establish reliable evaluation before comparing methods. Astra integration is a later stage. CaP-X learning is background, not a mandate to migrate this repository to a code-generating agent architecture.

S3. The adopted near-term route is V2 LDS adaptation (L1–L3), followed by a single-A800 feasibility gate of 50–100 actual optimizer updates. Each update includes original video/action and localization losses, preserves action-loss gradients into video LoRA, and requires memory/timing, finite gradients, parameter-change and save/reload/continue evidence. Engineering success does not imply benchmark gains. TF-CAG, C1–C5 and LDS+CAG are excluded. No new counterfactual action demonstrations: alternative-instruction localization queries without action ground truth receive localization supervision only. See the [single active plan](../.agents/plans/PLAN.md). Training authority follows the current explicit task; the active plan records the executed scope.

## Acceptance

A1. Freeze benchmark/BDDL/condition versions, exact model-input strings and text-cache keys, checkpoint and normalization-stat hashes, action preprocessing, inference settings, seeds/initial states, task IDs, trial counts and timeout policy. Unknown historical fields remain UNKNOWN.

A2. Report target contact (FG), faithful success (FS), designated old-target contact/success (BG/BS), counts and denominators per suite/task. Contact is not full grounding. Compound instructions require all required predicates; single-condition historical scores retain their caveats. Never substitute top-level any-condition success for FS.

A3. Compare methods on paired initial states and a fixed budget, retaining all prescribed failures. Separate paraphrase robustness, target switching, destination following and manipulation. Preserve ordinary-LIBERO capability checks. Development tasks must be separate from final evaluation; freeze metrics and meaningful improvement/acceptable regression criteria before a method run. No numerical improvement threshold has been approved yet.

A4. Engineering status: PASS / FAIL / NOT_RUN / BLOCKED / INCOMPLETE. Scientific assessment: SUPPORTED / REFUTED / INCONCLUSIVE, with evidence and comparison scope. A smoke test is not evidence of improved policy quality; rollout episodes are not independent training seeds.

A5. Completion requires targeted checks, related documentation updates, preserved raw evidence and explicit limits. Historical results must never be attached to the current code commit retrospectively.

## Maintenance scope

Maintain English and Simplified Chinese public docs together; machine-readable metrics are shared. Keep Git history, license notices, Fast-WAM core, LIBERO training/evaluation and relevant model variants. The user authorized removing RoboTwin-exclusive files on 2026-12-01. Shared model/data/training capabilities remain available for future benchmarks. Keep weights, datasets, environments, credentials and bulk videos outside tracked Git content.

## Operational maintenance acceptance

Maintain through explicit tasks/handoffs rather than implicit monitoring. Local commits within the authorized task are allowed; push/main merge/resources require their respective authorization as defined in [workflow](workflow.md). Verify Mac, GitHub and HPC independently. The HPC persistent root does not identify its actual project/results directories. Preserve experiment/run/attempt identities, recoverable code and per-attempt evidence; retain one logical run across continuation. Distinguish weights from full training state, task skipping from episode recovery, and ordinary LIBERO from the external CF adapter. Mark recovery usable only after a verified run/save/stop/node-change/resume cycle. Missing access or metadata must remain explicit, not be inferred as experiment success/failure.
