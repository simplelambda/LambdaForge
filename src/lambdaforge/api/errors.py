"""Structured error hierarchy shared across Python API, CLI, HTTP and agents."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


class ForgeAPIError(RuntimeError):
    """Base structured error with machine-readable code and HTTP status."""

    code: str = "FORGE_ERROR"
    status_code: int = 500

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status_code: int | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code
        self.details = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": {
                "code": self.code,
                "message": str(self),
                "details": self.details,
            }
        }


class ValidationError(ForgeAPIError):
    """Raised when an API request or Work configuration fails validation."""

    code = "VALIDATION_ERROR"
    status_code = 400


class AuthenticationError(ForgeAPIError):
    """Raised when a session lacks a valid authentication credential."""

    code = "AUTHENTICATION_REQUIRED"
    status_code = 401


class AuthorizationError(ForgeAPIError):
    """Raised when an authenticated session lacks required capability or project scope."""

    code = "AUTHORIZATION_ERROR"
    status_code = 403


class NotFoundError(ForgeAPIError):
    """Raised when a requested project, Work, Study, artifact, or operation does not exist."""

    code = "NOT_FOUND"
    status_code = 404


class ConflictError(ForgeAPIError):
    """Raised when an immutable content or ownership conflict prevents mutation."""

    code = "CONFLICT"
    status_code = 409


class UnsupportedOperationError(ForgeAPIError):
    """Raised when an operation is explicitly unsupported by the active provider."""

    code = "UNSUPPORTED_OPERATION"
    status_code = 501
