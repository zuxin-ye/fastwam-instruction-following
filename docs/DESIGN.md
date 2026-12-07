# Design and code ownership

[简体中文](DESIGN_zh.md) · [Specification](SPEC.md)

## Existing code

Keep `src/fastwam/`, model variants and both LeRobot dataset implementations: deleting them would require a dedicated dependency and experiment audit. Keep LIBERO configs and training tools. New method controls should use Hydra configuration and modify the implementation responsible for the behavior, rather than adding parallel `*_new.py` files. Create research-specific config directories only when real configs exist.

The existing ordinary LIBERO flow is `run_libero_manager.py` → persistent GPU worker → `eval_libero_single.py` → environment execution → observation and scoring. The previous CF runs used an external adapter and `run_cf.sh`; these are not present in this checkout. Importing summary files does not install that integration.

## Intended interface, not implemented integration

Later: environment observations + exact instruction → policy client/server → action chunk → environment execution → new observations and independent task check. Define image layout, state/action units, normalization, chunk horizon, reset/cache ownership and completion/timeout semantics before connecting Astra. A returned action is not task completion.

## Records

The experiment index locates runs; historical task/suite files contain counts. Research notes explain interpretation. ROADMAP tracks durable stages; the Git-tracked `.agents/plans/PLAN.md` holds the only active task/handoff state shared by Mac, HPC and GitHub. English/Chinese prose carries the same conclusions; numeric evidence is not duplicated between languages.

`check_project.py` checks documentation links and evidence consistency offline. `audit_cf.py` reconstructs historical flags from explicit rollout and condition paths; it does not run a simulator, train a model, inspect videos or validate prompt delivery. No automatic HPC launcher, integrated run-receipt wrapper or background scheduler is implemented in this setup. Existing upstream training-state and task-skipping code is inspected below; end-to-end recovery is not validated.

## Inspected persistence and recovery paths

Source inspection at `a842be2755b74681c76a6e5a69e8bc81f410998f` (offline; no GPU execution):

- Training: `scripts/train.py` → `runtime.run_training` → `Wan22Trainer`. After Accelerator prepares model/optimizer/loader/scheduler, `_resume_or_load_checkpoint` dispatches a directory to `load_training_state`; a file loads model weights with optimizer=None. `save_checkpoint` writes weights and Accelerator state into separate `checkpoints/weights/step_*.pt` and `checkpoints/state/step_*` paths. The latter also receives `trainer_state.json` (global_step, epoch, batch_in_epoch).
- `load_training_state` calls Accelerator.load_state and restores data progress through `ResumableEpochSampler`. Missing trainer metadata skips data progress; a step inferred from a directory name is not proof of exact recovery. Writes are not a verified transactional save, and runtime compatibility/completeness must be checked. Changed GPU/process counts alter the sampler offset calculation. Full save/stop/node-change/resume validation is NOT_RUN.
- Ordinary LIBERO: `run_libero_manager.py` seeds a persistent worker queue; crashed worker tasks may be requeued. `eval_libero_single._run_task_to_file` executes all trials before writing one task JSON via a temporary file and os.replace. Worker skipping and manager completion use filename existence, not JSON completeness, seed/config/initial-state identity or requested trial count. There is no verified per-episode missing-sample continuation. Reusing the directory can reset queue/status/failed-task records and truncate worker logs; it is not a safe resume recipe.
- Prompt flow: LIBERO task description → DEFAULT_PROMPT formatting → model.infer_action/infer_joint → FastWAM.encode_prompt. The inspected FastWAM action path encodes the supplied text and builds video KV cache within the inference call; compiled callables are retained separately. This does not establish prompt delivery/cache identity in the missing external CF adapter. Environment and action ensembler reset per episode.
- `run_cf.sh` and the historical external CF server/adapter are absent. Their actual deployed source, sample persistence and recovery interface remain unverified.

The maintenance workflow uses manual run/attempt records; it adds no launcher or live job controls. Treat source presence, offline checks and end-to-end recovery validation as separate claims.
