"""Non-executing metadata descriptions of installed entry-point extensions."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PluginDescriptor:
    """Describe one installed or resolved extension entry point."""

    kind: str
    name: str
    value: str
    distribution: str | None = None
    version: str | None = None
    entry_point_group: str | None = None

    @property
    def group(self) -> str:
        """Return the canonical entry-point group."""
        if self.entry_point_group:
            return self.entry_point_group
        return f"lambdaforge.{self.kind}"

    def to_dict(self) -> dict[str, str | None]:
        """Return stable JSON-compatible metadata for manifests and APIs."""
        return {
            "kind": self.kind,
            "name": self.name,
            "group": self.group,
            "value": self.value,
            "distribution": self.distribution,
            "version": self.version,
        }

    def sort_key(self) -> tuple[str, str, str, str, str, str]:
        """Return the canonical ordering key used by manifests."""
        return (
            self.kind,
            self.name,
            self.group,
            self.distribution or "",
            self.version or "",
            self.value,
        )


__all__ = ["PluginDescriptor"]
