---
name: recovery-operations
description: Use when modifying execution recovery, cancellation, operational health/incidents, Fleet coordination, or managed environment preparation.
---

# Recovery, Operational Reliability & Environment Deployment

## Source Ownership
- `src/lambdaforge/work/recovery.py`, `src/lambdaforge/work/state.py`
- `src/lambdaforge/controlplane/ManagedEnvironmentProvider.py`, `EnvironmentIdentity.py`, `OperationalHealth.py`, `OperationalIncidents.py`, `MonitorService.py`

## Invariants
1. Recovery is identity-checked, ownership-checked, and capability-aware; never duplicate completed evidence or active Jobs.
2. Adaptive recovery requires valid authoritative controller state; missing/corrupt state is never a fresh start.
3. Unknown or stale remote observation is never success, failure, or permission for destructive cleanup.
4. `ManagedEnvironmentProvider._verify(..., plan=None)` must never import `torch`.
5. Unsupported Fleet migration/adoption/continuation must fail explicitly rather than replaying locally.

## Required Regression Tests
- `tests/controlplane/test_project_isolation.py`, `tests/test_authoring_effect_contracts.py`, `tests/test_reform_acceptance.py`.
