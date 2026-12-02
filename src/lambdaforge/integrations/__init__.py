"""Official optional integrations with sibling SimpleLambda libraries."""

from lambdaforge.LazyExports import LazyExports

LazyExports.install(
    __name__,
    {
        "LambdaModelsCatalog": (
            "lambdaforge.integrations.lambdamodels.catalog",
            "LambdaModelsCatalog",
        ),
        "LambdaTrainWork": (
            "lambdaforge.integrations.lambdatrain.LearningWork",
            "LambdaTrainWork",
        ),
        "ForgeTelemetrySink": (
            "lambdaforge.integrations.lambdatrain.bridge",
            "ForgeTelemetrySink",
        ),
        "build_execution_context": (
            "lambdaforge.integrations.lambdatrain.bridge",
            "build_execution_context",
        ),
        "build_resource_grant": (
            "lambdaforge.integrations.lambdatrain.bridge",
            "build_resource_grant",
        ),
    },
)

__all__ = [
    "ForgeTelemetrySink",
    "LambdaModelsCatalog",
    "LambdaTrainWork",
    "build_execution_context",
    "build_resource_grant",
]
