"""Thin optional integration with SimpleLambda/LambdaModels.

Never duplicates model architectures, schemas, or mathematical operators. All
metadata, validation, construction, and learned-state persistence delegate to
LambdaModels' public API when installed.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any


class LambdaModelsUnavailableError(ImportError):
    """Raised when an operation requires optional LambdaModels which is not installed."""


def is_available() -> bool:
    """Return True if ``lambdamodels`` can be imported without importing heavy backends."""
    try:
        importlib.import_module("lambdamodels")
    except ImportError:
        return False
    return True


def require_lambdamodels() -> Any:
    """Import and return the ``lambdamodels`` top-level module or raise a clear error."""
    try:
        return importlib.import_module("lambdamodels")
    except ImportError as error:
        raise LambdaModelsUnavailableError(
            "LambdaModels is an optional scientific modelling provider and is not installed "
            "in this environment. Install an authorized LambdaModels wheel or exact revision "
            "before resolving or building LambdaModels components."
        ) from error


def list_components(
    *,
    category: str | None = None,
    family: Any = None,
    backend: Any = None,
    capability: str | None = None,
    search: str | None = None,
) -> list[dict[str, Any]]:
    """List available LambdaModels components without importing Torch or sklearn."""
    lm = require_lambdamodels()
    catalog = lm.default_catalog()
    descriptors = catalog.list(
        category=category,
        family=family,
        backend=backend,
        capability=capability,
        search=search,
    )
    return [descriptor.to_dict() for descriptor in descriptors]


def describe_component(identifier: str, *, category: str | None = None) -> dict[str, Any]:
    """Return full metadata for one LambdaModels component."""
    lm = require_lambdamodels()
    descriptor = lm.default_catalog().describe(identifier, category=category)
    return dict(descriptor.to_dict())


def component_schema(identifier: str, *, category: str | None = None) -> dict[str, Any]:
    """Return the static JSON schema owned by LambdaModels for one component."""
    lm = require_lambdamodels()
    return dict(lm.default_catalog().schema(identifier, category=category))


def validate_component_config(
    identifier_or_spec: str | Mapping[str, Any],
    config: Mapping[str, Any] | None = None,
    *,
    category: str | None = None,
) -> dict[str, Any]:
    """Delegate component configuration validation directly to LambdaModels."""
    lm = require_lambdamodels()
    catalog = lm.default_catalog()
    if isinstance(identifier_or_spec, Mapping):
        spec = lm.parse_config(identifier_or_spec)
        return dict(catalog.validate(spec.type, spec.params, category=category))
    return dict(catalog.validate(identifier_or_spec, config, category=category))


def build_component(
    identifier_or_spec: str | Mapping[str, Any],
    config: Mapping[str, Any] | None = None,
    *,
    category: str | None = None,
    **kwargs: Any,
) -> Any:
    """Construct a component through LambdaModels' public catalog."""
    lm = require_lambdamodels()
    if isinstance(identifier_or_spec, Mapping):
        if kwargs or category is not None:
            spec = lm.parse_config(identifier_or_spec)
            merged = dict(spec.params)
            merged.update(kwargs)
            return lm.default_catalog().build(spec.type, merged, category=category)
        return lm.build_from_config(identifier_or_spec)
    return lm.default_catalog().build(identifier_or_spec, config, category=category, **kwargs)


def save_model_artifact(
    model: Any,
    directory: str | Path,
    *,
    config: Mapping[str, Any] | None = None,
    mode: str = "complete",
    overwrite: bool = False,
) -> Path:
    """Persist a LambdaModels neural model using LambdaModels' verified artifact format."""
    require_lambdamodels()
    neural = importlib.import_module("lambdamodels.persistence.neural")
    return Path(
        neural.save_neural_model(
            model,
            Path(directory),
            config=config,
            mode=mode,
            overwrite=overwrite,
        )
    )


def load_model_artifact(
    directory: str | Path,
    *,
    model: Any = None,
    map_location: str = "cpu",
    strict: bool = True,
) -> Any:
    """Load and verify a LambdaModels neural model artifact."""
    require_lambdamodels()
    neural = importlib.import_module("lambdamodels.persistence.neural")
    return neural.load_neural_model(
        Path(directory),
        model=model,
        map_location=map_location,
        strict=strict,
    )


class LambdaModelsCatalog:
    """Object-oriented facade over LambdaModels discovery and construction."""

    @staticmethod
    def is_available() -> bool:
        return is_available()

    @staticmethod
    def list(
        *,
        category: str | None = None,
        family: Any = None,
        backend: Any = None,
        capability: str | None = None,
        search: str | None = None,
    ) -> list[dict[str, Any]]:
        return list_components(
            category=category,
            family=family,
            backend=backend,
            capability=capability,
            search=search,
        )

    @staticmethod
    def describe(identifier: str, *, category: str | None = None) -> dict[str, Any]:
        return describe_component(identifier, category=category)

    @staticmethod
    def schema(identifier: str, *, category: str | None = None) -> dict[str, Any]:
        return component_schema(identifier, category=category)

    @staticmethod
    def validate(
        identifier_or_spec: str | Mapping[str, Any],
        config: Mapping[str, Any] | None = None,
        *,
        category: str | None = None,
    ) -> dict[str, Any]:
        return validate_component_config(identifier_or_spec, config, category=category)

    @staticmethod
    def build(
        identifier_or_spec: str | Mapping[str, Any],
        config: Mapping[str, Any] | None = None,
        *,
        category: str | None = None,
        **kwargs: Any,
    ) -> Any:
        return build_component(identifier_or_spec, config, category=category, **kwargs)
