# Design and code ownership

[简体中文](DESIGN_zh.md) · [Specification](SPEC.md)

## Existing code

Keep `src/fastwam/`, model variants and both LeRobot dataset implementations: deleting them would require a dedicated dependency and experiment audit. Keep LIBERO configs and training tools. New method controls should use Hydra configuration and modify the implementation responsible for the behavior, rather than adding parallel `*_new.py` files. Create research-specific config directories only when real configs exist.

The existing ordinary LIBERO flow is `run_libero_manager.py` → persistent GPU worker → `eval_libero_single.py` → environment execution → observation and scoring. The previous CF runs used an external adapter and `run_cf.sh`; these are not present in this checkout. Importing summary files does not install that integration.

## Intended interface, not implemented integration

Later: environment observations + exact instruction → policy client/server → action chunk → environment execution → new observations and independent task check. Define image layout, state/action units, normalization, chunk horizon, reset/cache ownership and completion/timeout semantics before connecting Astra. A returned action is not task completion.

## Records

The experiment index locates runs; historical task/suite files contain counts. Research notes explain interpretation. ROADMAP tracks durable stages; the ignored local PLAN holds the only active todo list. English/Chinese prose carries the same conclusions; numeric evidence is not duplicated between languages.

`check_project.py` checks documentation links and evidence consistency offline. `audit_cf.py` reconstructs historical flags from explicit rollout and condition paths; it does not run a simulator, train a model, inspect videos or validate prompt delivery. No automatic HPC launcher, run-receipt wrapper, resume mechanism or background scheduler is implemented in this setup.
