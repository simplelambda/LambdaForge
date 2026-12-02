---
name: learning-integration
description: Use when modifying LambdaTrainWork, resource grant translation, telemetry sinks, managed dataset adaptation, or LambdaModels component bridges.
---

# LambdaTrain & LambdaModels Integration

## Source Ownership
- `src/lambdaforge/integrations/lambdatrain/bridge.py`
- `src/lambdaforge/integrations/lambdatrain/LearningWork.py`
- `src/lambdaforge/integrations/lambdamodels/catalog.py`

## Non-Negotiable Invariants
1. **Local visible GPU indices**: `CUDA_VISIBLE_DEVICES="2"` exposes 1 GPU -> local index `(0,)`, NEVER `(2,)`. Handle UUID and MIG tokens. Reject explicit `accelerator="cuda"` when 0 GPUs are granted or requested count exceeds granted count.
2. **Real telemetry contract**: Consume `METRIC_OBSERVED` payloads (`metric`, `status`, `scalar`, `valid_support`, `total_support`, `undefined_reason`, `window`). Ignore non-`computed` statuses. Deduplicate `(stage_id, population, step, metric)`. Stream incrementally to JSONL (`telemetry_path`) rather than accumulating unbounded RAM history.
3. **Exact dataset identity**: Extract `WorkInput.content_id` / `WorkInput.sha256` for `PopulationProvenance.source_id`. Never fall back to display `name` or invented defaults.
4. **Zero schema duplication**: Delegate validation to `lambdatrain.config` and `lambdamodels.default_catalog()`.
5. **No silent error suppression**: `save_model=True` must publish the complete artifact directory and raise on failure; cancelled/interrupted runs must never report `completed_cleanly=True`.

## Required Regression Tests
- `tests/test_reform_acceptance.py` (Scenarios B, C, H + managed `WorkRunner` execution, `METRIC_OBSERVED` streaming, `WorkInput` identity, and negative CUDA grant tests).
