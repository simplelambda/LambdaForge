"""Official integration with SimpleLambda/LambdaTrain."""

from lambdaforge.integrations.lambdatrain.bridge import (
    EffectiveResourceGrant,
    ForgeCancellationBridge,
    ForgeTelemetrySink,
    LambdaTrainUnavailableError,
    ObjectiveBinding,
    adapt_managed_dataset,
    build_execution_context,
    build_resource_grant,
    is_available,
    parse_visible_gpu_tokens,
    require_lambdatrain,
    resolve_effective_resource_grant,
    validate_learning_spec,
    validate_procedure_config,
    validate_trainer_config,
)
from lambdaforge.integrations.lambdatrain.LearningWork import LambdaTrainWork

__all__ = [
    "EffectiveResourceGrant",
    "ForgeCancellationBridge",
    "ForgeTelemetrySink",
    "LambdaTrainUnavailableError",
    "LambdaTrainWork",
    "ObjectiveBinding",
    "adapt_managed_dataset",
    "build_execution_context",
    "build_resource_grant",
    "is_available",
    "parse_visible_gpu_tokens",
    "require_lambdatrain",
    "resolve_effective_resource_grant",
    "validate_learning_spec",
    "validate_procedure_config",
    "validate_trainer_config",
]
