"""Resolve exact Work dataset selectors and enforce submission-time content pins."""

import json
import os
from collections.abc import Callable
from pathlib import Path

from lambdaforge.data.DatasetReference import DatasetReference
from lambdaforge.data.DatasetRegistry import DatasetRegistry
from lambdaforge.data.errors import DatasetResolutionError

DatasetLookup = Callable[[str], str]
SNAPSHOT_VARIABLE = "LAMBDAFORGE_DATASET_INPUT_IDS"


def dataset_reference(value: object) -> DatasetReference:
    configured = str(value)
    reference = DatasetReference.parse(
        configured if configured.startswith("dataset:") else f"dataset:{configured}"
    )
    if reference.version is None:
        raise ValueError("Work dataset inputs require an exact NAME@VERSION selector.")
    return reference


def dataset_registry(source_dir: Path) -> DatasetRegistry:
    return DatasetRegistry(
        os.environ.get("LAMBDAFORGE_DATASET_REGISTRY") or DatasetRegistry.project_path(source_dir)
    )


def verify_dataset_pin(selector: str, observed: str | None) -> None:
    snapshot = os.environ.get(SNAPSHOT_VARIABLE)
    if snapshot is None:
        return
    pins = json.loads(snapshot)
    if not isinstance(pins, dict) or not observed or pins.get(selector) != observed:
        raise DatasetResolutionError(
            f"Dataset {selector!r} on the execution host does not match the exact content "
            "reviewed for submission. Inspect and resubmit; no identity was changed."
        )


def registered_dataset_id(source_dir: Path, selector: str, *, check_placement: bool = False) -> str:
    record = dataset_registry(source_dir).get(selector)
    verify_dataset_pin(selector, record.dataset_id)
    if check_placement and SNAPSHOT_VARIABLE in os.environ:
        from lambdaforge.data.DatasetOperations import DatasetOperations

        cluster = os.environ.get("LAMBDAFORGE_CLUSTER", "local")
        placement = next((item for item in record.placements if item.cluster == cluster), None)
        manifest = DatasetOperations.inspect(placement.root) if placement is not None else {}
        if (
            not manifest.get("manifest_valid")
            or manifest.get("name") != record.name
            or manifest.get("version") != record.version
            or manifest.get("dataset_id") != record.dataset_id
        ):
            raise DatasetResolutionError(
                f"Dataset {selector!r} no longer has a matching published manifest on {cluster!r}."
            )
    return record.dataset_id
