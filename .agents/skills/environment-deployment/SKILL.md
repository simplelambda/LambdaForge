---
name: environment-deployment
description: Use when modifying ManagedEnvironmentProvider, ExecutionBundleBuilder, ProjectWheelBuilder, CudaCompatibilityResolver, ControlPlane/ClusterService environment preparation, offline wheelhouses, or NativeEnvironment/ToolRuntimeService integration.
---

# Managed Environment & Deployment Skill

## Core Architecture
- **Code identity**: consumer project source and built wheel (`ProjectWheelBuilder`).
- **Dependency specification**: consumer `pyproject.toml`, `requirements.txt`, and optional `NativeEnvironmentSpecification` / `ToolRuntimeSpecification`.
- **PyTorch resolution policy**: `project_requires_pytorch(project_root, ...)` in `src/lambdaforge/controlplane/CudaCompatibilityResolver.py` using `packaging.requirements.Requirement` + `Marker.evaluate` + wheel version-specifier matching.
- **Prepared environment**: immutable content-addressed prefix managed by `ManagedEnvironmentProvider` with completion receipt `.lambdaforge-environment.json`.

## Hard Invariants
1. **No unconditional PyTorch coupling**: A GPU request (`gpu > 0`) alone NEVER implies PyTorch. `project_requires_pytorch()` evaluates PEP 508 markers against the target runtime environment across both `pyproject.toml` and `requirements.txt` (handling extras such as `lambdatrain[neural]` and matching wheel versions against specifiers, while rejecting impossible Python-version markers).
   Use `target_requires_pytorch` with the selected interpreter and configured wheelhouse. Skip inaccessible metadata candidates and report unresolved required metadata explicitly. A provisioning-only dry run can report a pending runtime.
2. **Offline wheel building**: `ProjectWheelBuilder.build` supports offline builds via `LAMBDAFORGE_OFFLINE_WHEEL_BUILD=1` and automatic `--no-build-isolation` fallback when isolated builds hit network/index errors.
3. **No-torch verification**: When `TorchInstallationPlan` is `None`, `ManagedEnvironmentProvider._verify` verifies `import lambdaforge` and prints `no-torch` without importing `torch`.
4. **Offline wheelhouse fidelity**: When `bundle.offline=True`, `ManagedEnvironmentProvider` installs strictly with `--no-index --find-links <remote>/wheelhouse`, followed by `pip check` and verification.
5. **Fail-closed prefix preservation**: `EnvironmentPublication.build` NEVER silently deletes an existing unsealed prefix without a readiness receipt.
6. **Concurrent preparation serialization**: Preparation locks (`CacheBuildLease`) serialize concurrent builders for the same `environment_id`.

## Required Regression Tests
- `tests/test_managed_deployment_milestone.py`, `tests/test_sixth_implementation_verification.py`, `tests/test_seventh_implementation_verification.py`, `tests/controlplane/test_managed_bootstrap.py`.
