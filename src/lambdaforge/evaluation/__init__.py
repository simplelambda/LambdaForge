"""Group-aware cross-validation and explicit evaluation contracts."""

from lambdaforge.evaluation.cross_validation import CVResult, FoldFit, cross_validate
from lambdaforge.evaluation.folds import Fold, FoldPlan, plan_folds
from lambdaforge.evaluation.groups import GroupAssignment, group_diagnostics
from lambdaforge.evaluation.multilabel import multilabel_metrics

__all__ = [
    "CVResult",
    "Fold",
    "FoldFit",
    "FoldPlan",
    "GroupAssignment",
    "cross_validate",
    "group_diagnostics",
    "multilabel_metrics",
    "plan_folds",
]
