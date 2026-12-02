---
name: architecture-boundaries
description: Use when modifying LambdaForge core architecture, adding modules, or deciding whether functionality belongs in LambdaForge, LambdaTrain, or LambdaModels.
---

# LambdaForge Architecture & Ecosystem Boundaries

## Source Ownership
- `LambdaModels` owns model architectures, layers, clustering, distances, optimal transport, topology, and learned-state serialization.
- `LambdaTrain` owns training engines (`torch`, `lightning`, `classical`), losses, learning metrics, objectives, data batching, `LearningProcedure`, and checkpoint contents.
- `LambdaForge` owns Projects, `Work`, Studies/HPO, Executions/Runs/Attempts/Jobs, clusters/resources/environments, managed datasets, general artifacts/transfers, result queries, study analysis, public APIs, CLI, and agents.

## Core Invariants
1. One authoritative lifecycle: `Work` -> `Execution` -> `Run` -> `Attempt` -> `Job` via `Work.run(...)`.
2. Lightweight core: `import lambdaforge`, `LambdaForgeAPI`, `WorkRunner`, `DatasetService`, `EnvironmentManifest`, and `ManagedEnvironmentProvider._verify(..., plan=None)` must never require `torch`, `lightning`, `torchmetrics`, or `textual`.
3. Never restore deleted scientific packages (`nn/`, `metrics/`, `training/`, `clustering/`, `distances/`, `topology/`, `estimators/`, `evaluation/`, `etl/`, `catalog/`, `plugins/`, `tracking/`, `tui/`).
4. Never modify `LambdaModels` or `LambdaTrain` from LambdaForge tasks; document upstream gaps instead.

## Required Verification
- Subprocess test blocking `torch`, `lightning`, `torchmetrics`, `textual`, `textual_plot`.
- Wheel inspection confirming 0 forbidden modules and 0 heavy core dependencies.
