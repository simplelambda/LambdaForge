---
name: execution-lifecycle
description: Use when modifying WorkRunner, WorkConfig, execution planning, Work outputs/checkpoints, or process supervision.
---

# Work & Execution Lifecycle

## Source Ownership
- `src/lambdaforge/work/Work.py`, `config.py`, `runner.py`, `execution_plan.py`, `input_serialization.py`, `pruning_evidence.py`, `run_executor.py`, `resource_scheduler.py`, `adaptive_study.py`, `fixed_executor.py`, `models.py`, `outputs.py`, `checkpoints.py`
- `src/lambdaforge/runtime/ProcessGuard.py`
- `src/lambdaforge/controlplane/ProcessSupervisor.py`

## Invariants
1. `Work -> Execution -> Run -> Attempt -> Job` are distinct identities; never conflate them.
2. `Work.run(...)` is the sole scientific entry point; constructors take no required arguments.
3. Execution modules maintain strict one-way layering (`execution_plan -> input_serialization -> pruning_evidence -> run_executor -> resource_scheduler -> adaptive_study -> fixed_executor -> runner`): no wildcard imports, no duplicate mutable caches/constants, and no reverse imports of `runner`.
4. Pure-Python Works must never trigger `import torch` in `WorkRunner`, `ProcessGuard`, `ReproducibilityProfile`, or `EnvironmentManifest`.
5. Healthy sibling Runs survive a failed Run; never automatically retry arbitrary consumer exceptions.
6. `ProcessGuard` enforces parent-death guards, CPU thread caps, and descendant process-tree cleanup.

## Required Regression Tests
- `tests/work/test_work_runtime_012.py`, `tests/test_process_interruptions.py`, `tests/test_reform_acceptance.py`.
