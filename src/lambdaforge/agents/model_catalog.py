"""Optional LambdaModels component contract inspection without importing Torch."""

from __future__ import annotations

from typing import Any

from lambdaforge.integrations.lambdamodels import catalog as lm_catalog


def list_models(*, query: str = "") -> list[dict[str, Any]]:
    """List installed LambdaModels model components without importing Torch."""
    if not lm_catalog.is_available():
        return []
    components = lm_catalog.list_components(search=query or None)
    return [
        {
            "id": item.get("id"),
            "name": item.get("name") or item.get("id"),
            "category": item.get("category"),
            "family": item.get("family"),
            "backend": item.get("backend"),
            "provider": "lambdamodels",
            "signature_loaded": False,
        }
        for item in components
    ]


def model_contract(name: str) -> dict[str, Any]:
    """Return metadata and static schema for a LambdaModels component without importing Torch."""
    if not isinstance(name, str) or not name.strip() or len(name) > 120:
        raise ValueError("Provide a valid component identifier from list_model_catalog.")
    if not lm_catalog.is_available():
        raise ValueError(
            "LambdaModels is not installed in this environment. Install an authorized "
            "LambdaModels package to inspect model contracts."
        )
    descriptor = lm_catalog.describe_component(name.strip())
    schema = lm_catalog.component_schema(name.strip())
    return {
        "name": descriptor.get("name") or name.strip(),
        "id": descriptor.get("id"),
        "provider": "lambdamodels",
        "category": descriptor.get("category"),
        "family": descriptor.get("family"),
        "backend": descriptor.get("backend"),
        "description": descriptor.get("description"),
        "config_schema": schema,
        "capabilities": descriptor.get("capabilities"),
        "backend_imported": False,
    }


__all__ = ["list_models", "model_contract"]
