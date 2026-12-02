---
name: resource-management
description: Use when modifying EffectiveResourceGrant, GPUGrant, SharedGPUAdmission, HostObservation, resource_scheduler, or WorkRuntime resource binding.
---

# Resource Management & Effective Resource Grants

## Source Ownership
- `src/lambdaforge/runtime/EffectiveResourceGrant.py` — authoritative effective process allocation (`EffectiveResourceGrant`, `resolve_effective_resource_grant`, `restrict_effective_grant`, `parse_visible_gpu_tokens`)
- `src/lambdaforge/runtime/` (`GPUGrant.py`, `SharedGPUAdmission.py`, `GPUObservation.py`, `HostObservation.py`, `ProcessGuard.py`)
- `src/lambdaforge/work/resource_scheduler.py` — computational GPU/CPU scheduling, admission, retry & live telemetry (shares `parse_visible_gpu_tokens`)
- `src/lambdaforge/work/runtime.py` & `Work.py` — binds `Work.resource_grant` and accepts provider `effective_grant` / `granted_gpu_tokens`

## Invariants
1. `WorkResources` is a **request**; `EffectiveResourceGrant` is the **authoritative effective allocation** bounded by real OS CPU affinity and provider-owned GPU visibility.
2. Never invent GPU authorization when `CUDA_VISIBLE_DEVICES` is unset and no verified provider grant exists.
3. Never widen inherited `CUDA_VISIBLE_DEVICES`; reject duplicate GPU tokens (`"2,2"`) and explicit `granted_gpu_tokens` outside inherited visibility or when GPUs are hidden (`""`, `"-1"`, `"none"`, `"NoDevFiles"`, `"void"`).
4. Always separate opaque physical/UUID/MIG tokens (`physical_tokens`) from process-local indices (`local_indices` in `0..K-1`).
5. Always cap `max_cpu_threads` by actual process CPU affinity (`ProcessGuard().available_cpu_ids()`); distinguish `authorized`, `enforced`, `observed`, and `advisory` limits. Under `strict=True` (and `LAMBDAFORGE_STRICT_RESOURCES=1`), unverified `memory`, `gpu_memory`, and `storage` requirements MUST fail closed rather than silently becoming advisory guarantees.
6. `LambdaTrainWork` (`build_execution_context`) always derives its learning grant from `work.resource_grant` via `restrict_effective_grant` (explicit `accelerator` may only narrow, never reconstruct or broaden).

## Required Regression Tests
- `tests/test_execution_core_consolidation.py`, `tests/test_milestone_a_b_regressions.py`, `tests/runtime/`.
