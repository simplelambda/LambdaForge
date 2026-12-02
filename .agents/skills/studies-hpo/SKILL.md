---
name: studies-hpo
description: Use when modifying ParameterSpace, SobolSearch, BayesianSampler, ObjectiveUtility, AdaptiveResources, ScientificDesign, or StudyAnalysis.
---

# Studies, HPO & Scientific Analysis

## Source Ownership
- `src/lambdaforge/hpo/` (`ParameterSpace.py`, `SobolSearch.py`, `BayesianSampler.py`, `ObjectiveUtility.py`, `AdaptiveResources.py`, `ScientificDesign.py`, `StudyInsights.py`)
- `src/lambdaforge/analysis/` (`StudyAnalysis.py`, `MetricCatalog.py`, `MetricRegistry.py`, `Report.py`)

## Invariants
1. Separate scientific planning (which config/seed/fidelity to evaluate) from computational scheduling (where/when to run).
2. `SobolSearch` and `BayesianSampler` load `torch`/`botorch` lazily so core imports remain lightweight; `BayesianSampler.available()` returns `False` cleanly when absent.
3. Distinguish completed, partial, censored, pruned, failed, predicted, missing, and corrupt evidence; never pool non-comparable observations.
4. One `ObjectiveUtility` owns HPO decisions; guardrails are authored, never inferred.
5. `MetricRegistry` owns only unambiguous direction/range metadata; mathematical metric computation belongs to `LambdaTrain`.

## Required Regression Tests
- `tests/hpo/`, `tests/analysis/`, `tests/work/test_study_observability_012.py`.
