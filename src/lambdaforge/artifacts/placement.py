"""Automatic content-addressed data placement for Work submission and execution.

Reuses the authoritative ``ArtifactService`` and ``TransferService`` (and
existing ``DatasetRegistry`` where applicable) without introducing a second
registry. Resolves immutable content identities, discovers available replicas,
safely repairs unambiguous metadata inconsistencies, transfers missing content,
verifies destination integrity, and produces exact local bindings for Work runs.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lambdaforge.artifacts.service import ArtifactService
from lambdaforge.artifacts.transfers import TransferReceipt, TransferService


@dataclass(frozen=True, slots=True)
class PlacementBinding:
    """Exact verified binding of one immutable artifact/dataset on a target endpoint."""

    artifact_id: str
    content_hash: str
    endpoint: str
    path: str
    route: str
    deduplicated: bool
    verified: bool
    metadata_repaired: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "content_hash": self.content_hash,
            "endpoint": self.endpoint,
            "path": self.path,
            "route": self.route,
            "deduplicated": self.deduplicated,
            "verified": self.verified,
            "metadata_repaired": self.metadata_repaired,
        }


class DataPlacementService:
    """Resolve, verify, and materialize immutable artifact/dataset inputs before execution."""

    def __init__(
        self,
        artifacts: ArtifactService,
        transfers: TransferService,
    ) -> None:
        self.artifacts = artifacts
        self.transfers = transfers

    def ensure_placed(
        self,
        artifact_ids: Sequence[str],
        *,
        target_endpoint: str,
        target_root: str | Path,
        preferred_source_endpoint: str | None = None,
        allow_relay: bool = False,
        progress_callback: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[PlacementBinding, ...]:
        """Materialize every required immutable artifact onto ``target_endpoint``.

        - Never infers missing data from offline/unavailable endpoints.
        - Never overwrites conflicting immutable content.
        - Repairs safe unambiguous metadata inconsistencies when target already
          holds exact hash-verified bytes at the canonical target path.
        """
        transport = self.transfers._transport_for(target_endpoint)
        root_str = transport.normalize_path(target_root)
        bindings: list[PlacementBinding] = []

        for artifact_id in artifact_ids:
            record = self.artifacts.get(artifact_id)
            if record is None:
                raise KeyError(f"Unknown artifact or dataset identity: {artifact_id!r}")
            digest_token = record.manifest.content_hash.removeprefix("sha256:")[:16]
            canonical_dest = (
                f"{root_str.rstrip('/')}/{artifact_id.replace('/', '_')}-{digest_token}"
            )
            plan = self.transfers.plan(
                artifact_id,
                destination_endpoint=target_endpoint,
                destination_path=canonical_dest,
                preferred_source_endpoint=preferred_source_endpoint,
                allow_relay=allow_relay,
                verify_existing=True,
            )
            receipt: TransferReceipt = self.transfers.execute(
                plan,
                progress_callback=progress_callback,
                cancel_check=cancel_check,
            )
            bindings.append(
                PlacementBinding(
                    artifact_id=artifact_id,
                    content_hash=record.manifest.content_hash,
                    endpoint=target_endpoint,
                    path=receipt.plan.destination_path,
                    route=receipt.plan.route.value,
                    deduplicated=receipt.deduplicated,
                    verified=receipt.verified,
                    metadata_repaired=receipt.metadata_repaired,
                )
            )
        return tuple(bindings)


__all__ = [
    "DataPlacementService",
    "PlacementBinding",
]
