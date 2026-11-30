"""Actionable diagnostics for operational LambdaForge boundaries."""

from typing import TYPE_CHECKING

from lambdaforge.diagnostics.models import (
    ErrorCategory,
    ErrorDiagnostic,
    LambdaForgeError,
    RetryDisposition,
    diagnostic,
)
from lambdaforge.diagnostics.rendering import DiagnosticRenderer
from lambdaforge.LazyExports import LazyExports

if TYPE_CHECKING:
    from lambdaforge.diagnostics.service import (
        DiagnosticClassifier,
        DiagnosticContext,
        DiagnosticRecorder,
        job_failure_diagnostic,
        work_failure_diagnostic,
    )

LazyExports.install(
    __name__,
    {
        name: ("lambdaforge.diagnostics.service", name)
        for name in (
            "DiagnosticClassifier",
            "DiagnosticContext",
            "DiagnosticRecorder",
            "job_failure_diagnostic",
            "work_failure_diagnostic",
        )
    },
)

__all__ = [
    "DiagnosticClassifier",
    "DiagnosticContext",
    "DiagnosticRecorder",
    "DiagnosticRenderer",
    "ErrorCategory",
    "ErrorDiagnostic",
    "LambdaForgeError",
    "RetryDisposition",
    "diagnostic",
    "job_failure_diagnostic",
    "work_failure_diagnostic",
]
