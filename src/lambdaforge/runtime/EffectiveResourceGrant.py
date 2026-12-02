"""Authoritative effective process resource grant owned by LambdaForge runtime.

Distinguishes requested resources (``WorkResources`` / ``ResourceRequest``) from
actual effective process allocation constrained by OS CPU affinity and
provider-owned accelerator visibility (``CUDA_VISIBLE_DEVICES`` / ``GPUGrant``).
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from lambdaforge.runtime.ProcessGuard import ProcessGuard

if TYPE_CHECKING:
    from lambdaforge.work.models import WorkResources


DISABLED_GPU_TOKENS = frozenset({"-1", "none", "nodevfiles", "void"})


def parse_visible_gpu_tokens(raw_cuda: str | None) -> tuple[str, ...] | None:
    """Parse provider-owned ``CUDA_VISIBLE_DEVICES`` tokens without widening visibility.

    Returns:
    - ``None`` when the variable is unset.
    - ``()`` when explicitly hidden (empty string, ``-1``, ``none``, ``NoDevFiles``, or ``void``).
    - ``tuple[str, ...]`` of unique opaque physical/UUID/MIG device tokens in order.

    Raises:
    - ``ValueError`` when duplicate GPU tokens are present.
    """
    if raw_cuda is None:
        return None
    stripped = raw_cuda.strip()
    if stripped == "" or stripped.lower() in DISABLED_GPU_TOKENS:
        return ()
    tokens = tuple(token.strip() for token in stripped.split(",") if token.strip())
    if not tokens or any(token.lower() in DISABLED_GPU_TOKENS for token in tokens):
        return ()
    if len(set(tokens)) != len(tokens):
        raise ValueError("CUDA_VISIBLE_DEVICES contains duplicate allocated GPU tokens.")
    return tokens


def restrict_effective_grant(
    grant: EffectiveResourceGrant,
    *,
    accelerator: str = "auto",
) -> EffectiveResourceGrant:
    """Apply an explicit accelerator restriction to a bound grant without ever broadening it."""
    if accelerator not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"Unsupported accelerator {accelerator!r}; expected auto, cpu, or cuda.")
    if accelerator == "auto":
        return grant
    if accelerator == "cpu":
        return EffectiveResourceGrant(
            accelerator="cpu",
            physical_tokens=(),
            local_indices=None,
            cpu_affinity=grant.cpu_affinity,
            max_cpu_threads=grant.max_cpu_threads,
            max_dataloader_workers=grant.max_dataloader_workers,
            memory_limit_mb=grant.memory_limit_mb,
            enforced=tuple(item for item in grant.enforced if item != "cuda_visible_devices"),
            advisory=grant.advisory,
            authorized=tuple(item for item in grant.authorized if item != "cuda_visible_devices"),
            observed=dict(grant.observed),
        )
    # accelerator == "cuda"
    if not grant.physical_tokens or not grant.local_indices:
        raise ValueError(
            "Explicit accelerator='cuda' rejected: bound EffectiveResourceGrant exposes 0 GPUs."
        )
    return EffectiveResourceGrant(
        accelerator="cuda",
        physical_tokens=grant.physical_tokens,
        local_indices=grant.local_indices,
        cpu_affinity=grant.cpu_affinity,
        max_cpu_threads=grant.max_cpu_threads,
        max_dataloader_workers=grant.max_dataloader_workers,
        memory_limit_mb=grant.memory_limit_mb,
        enforced=grant.enforced,
        advisory=grant.advisory,
        authorized=grant.authorized,
        observed=dict(grant.observed),
    )


@dataclass(frozen=True, slots=True)
class EffectiveResourceGrant:
    """Authoritative effective process allocation distinct from requested resources.

    Separates opaque provider GPU tokens (physical IDs, UUIDs, MIG tokens) from
    process-local visible indices ``0..K-1``, caps CPU threads by real process CPU
    affinity, and distinguishes enforced limits from advisory budgets.
    """

    accelerator: str
    physical_tokens: tuple[str, ...]
    local_indices: tuple[int, ...] | None
    cpu_affinity: tuple[int, ...]
    max_cpu_threads: int | None
    max_dataloader_workers: int | None
    memory_limit_mb: int | None
    enforced: tuple[str, ...]
    advisory: tuple[str, ...]
    authorized: tuple[str, ...] = ()
    observed: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return portable JSON-compatible representation of the effective grant."""
        return {
            "accelerator": self.accelerator,
            "physical_tokens": list(self.physical_tokens),
            "local_indices": list(self.local_indices) if self.local_indices is not None else None,
            "cpu_affinity": list(self.cpu_affinity),
            "max_cpu_threads": self.max_cpu_threads,
            "max_dataloader_workers": self.max_dataloader_workers,
            "memory_limit_mb": self.memory_limit_mb,
            "authorized": list(self.authorized),
            "enforced": list(self.enforced),
            "observed": dict(self.observed),
            "advisory": list(self.advisory),
        }


def resolve_effective_resource_grant(
    work_resources: WorkResources | None = None,
    *,
    accelerator: str = "auto",
    granted_gpu_tokens: Sequence[str] | None = None,
    available_cpu_ids: Sequence[int] | None = None,
    strict: bool = False,
    enforced_memory_bytes: int | None = None,
    enforced_gpu_memory_bytes: int | None = None,
    enforced_storage_bytes: int | None = None,
    observed_resources: Mapping[str, Any] | None = None,
) -> EffectiveResourceGrant:
    """Compute the authoritative effective process grant from real OS/provider limits.

    Invariants:
    - CPU threads are ALWAYS bounded by actual process CPU affinity; requesting
      ``cpu=999`` on a 5-CPU affinity mask yields ``max_cpu_threads=5`` (or raises
      when ``strict=True``).
    - Inherited ``CUDA_VISIBLE_DEVICES`` is an inviolable process ceiling.
    - When ``CUDA_VISIBLE_DEVICES`` is unset and no provider ``granted_gpu_tokens``
      are supplied, GPU authorization is NEVER invented from ``WorkResources.gpu``.
    - Opaque physical/UUID/MIG tokens map to process-local indices ``0..K-1``.
    """
    if accelerator not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"Unsupported accelerator {accelerator!r}; expected auto, cpu, or cuda.")

    affinity = tuple(
        sorted(
            int(cpu)
            for cpu in (
                available_cpu_ids
                if available_cpu_ids is not None
                else ProcessGuard().available_cpu_ids()
            )
        )
    )
    affinity_count = max(1, len(affinity))

    inherited = parse_visible_gpu_tokens(os.environ.get("CUDA_VISIBLE_DEVICES"))
    explicit_tokens: tuple[str, ...] | None = None
    if granted_gpu_tokens is not None:
        raw_explicit = tuple(str(t).strip() for t in granted_gpu_tokens if str(t).strip())
        if any(tok.lower() in DISABLED_GPU_TOKENS for tok in raw_explicit):
            explicit_tokens = ()
        else:
            if len(set(raw_explicit)) != len(raw_explicit):
                raise ValueError("granted_gpu_tokens contains duplicate GPU tokens.")
            explicit_tokens = raw_explicit

    # Constrain explicit_tokens by inherited process visibility ceiling
    effective_tokens: tuple[str, ...] | None
    effective_local_map: tuple[int, ...]
    if inherited is not None:
        if len(inherited) == 0:
            if explicit_tokens:
                raise ValueError(
                    "Cannot grant GPU tokens when inherited CUDA_VISIBLE_DEVICES hides all GPUs."
                )
            effective_tokens = ()
            effective_local_map = ()
        elif explicit_tokens is not None:
            inherited_index = {tok: idx for idx, tok in enumerate(inherited)}
            missing = [tok for tok in explicit_tokens if tok not in inherited_index]
            if missing:
                raise ValueError(
                    f"Granted GPU token(s) {missing} are not visible in inherited "
                    f"CUDA_VISIBLE_DEVICES={list(inherited)}."
                )
            effective_tokens = explicit_tokens
            effective_local_map = tuple(inherited_index[tok] for tok in explicit_tokens)
        else:
            effective_tokens = inherited
            effective_local_map = tuple(range(len(inherited)))
    elif explicit_tokens is not None:
        effective_tokens = explicit_tokens
        effective_local_map = tuple(range(len(explicit_tokens)))
    else:
        # Unset CUDA_VISIBLE_DEVICES and no provider grant -> NO verified GPU allocation!
        effective_tokens = None
        effective_local_map = ()

    requested_gpus: int | None = int(work_resources.gpu) if work_resources is not None else None
    if requested_gpus is not None and requested_gpus < 0:
        raise ValueError("Requested GPU count cannot be negative.")

    enforced: list[str] = ["cpu_affinity"]
    advisory: list[str] = []

    if accelerator == "cpu":
        resolved_accelerator = "cpu"
        selected_tokens: tuple[str, ...] = ()
        local_indices: tuple[int, ...] | None = None
    elif requested_gpus == 0:
        if accelerator == "cuda":
            raise ValueError("Explicit accelerator='cuda' rejected: WorkResources grants 0 GPUs.")
        resolved_accelerator = "cpu"
        selected_tokens = ()
        local_indices = None
    elif effective_tokens is not None:
        exposed_count = len(effective_tokens)
        if exposed_count == 0:
            if accelerator == "cuda" or (requested_gpus is not None and requested_gpus > 0):
                raise ValueError(
                    "CUDA requested but effective process allocation exposes 0 visible GPUs."
                )
            resolved_accelerator = "cpu"
            selected_tokens = ()
            local_indices = None
        else:
            if requested_gpus is not None and requested_gpus > exposed_count:
                raise ValueError(
                    f"Requested {requested_gpus} GPU(s) exceeds effective grant of "
                    f"{exposed_count} visible device(s)."
                )
            grant_count = requested_gpus if requested_gpus is not None else exposed_count
            resolved_accelerator = accelerator
            selected_tokens = effective_tokens[:grant_count]
            local_indices = effective_local_map[:grant_count]
            enforced.append("cuda_visible_devices")
    else:
        # No verified provider GPU grant exists (CUDA_VISIBLE_DEVICES unset)
        if accelerator == "cuda":
            raise ValueError(
                "Explicit accelerator='cuda' rejected: no verified provider GPU allocation "
                "(CUDA_VISIBLE_DEVICES is unset and no provider GPU grant was supplied)."
            )
        if strict and requested_gpus is not None and requested_gpus > 0:
            raise ValueError(
                f"Strict resource policy rejected gpu={requested_gpus}: "
                "no verified provider GPU allocation."
            )
        resolved_accelerator = "cpu"
        selected_tokens = ()
        local_indices = None

    max_cpu_threads: int | None = None
    max_dataloader_workers: int | None = None
    memory_limit_mb: int | None = None
    authorized: list[str] = ["cpu_affinity"]
    if selected_tokens:
        authorized.append("cuda_visible_devices")

    if work_resources is not None:
        if work_resources.cpu > 0:
            requested_cpu = int(work_resources.cpu)
            if strict and requested_cpu > affinity_count:
                raise ValueError(
                    f"Strict resource policy rejected cpu={requested_cpu}: "
                    f"process CPU affinity only exposes {affinity_count} CPU(s)."
                )
            max_cpu_threads = min(requested_cpu, affinity_count)
            max_dataloader_workers = max(0, max_cpu_threads - 1)
            advisory.append("cpu_threads")
        if work_resources.memory > 0:
            requested_memory = int(work_resources.memory)
            if enforced_memory_bytes is not None and enforced_memory_bytes >= requested_memory:
                memory_limit_mb = max(1, int(enforced_memory_bytes // (1024 * 1024)))
                enforced.append("memory_limit_mb")
                authorized.append("memory_limit_mb")
            elif strict:
                raise ValueError(
                    f"Strict resource policy rejected unverified memory={requested_memory} bytes: "
                    "RAM limit is not enforced by the runtime/provider."
                )
            else:
                memory_limit_mb = max(1, int(requested_memory // (1024 * 1024)))
                advisory.append("memory_limit_mb")
        if work_resources.gpu_memory > 0:
            requested_gpu_mem = int(work_resources.gpu_memory)
            if (
                enforced_gpu_memory_bytes is not None
                and enforced_gpu_memory_bytes >= requested_gpu_mem
            ):
                enforced.append("gpu_memory_bytes")
                authorized.append("gpu_memory_bytes")
            elif strict:
                raise ValueError(
                    f"Strict resource policy rejected unverified gpu_memory={requested_gpu_mem} "
                    "bytes: GPU memory limit is not enforced by the runtime/provider."
                )
            else:
                advisory.append("gpu_memory_bytes")
        if work_resources.storage > 0:
            requested_storage = int(work_resources.storage)
            if (
                enforced_storage_bytes is not None
                and enforced_storage_bytes >= requested_storage
            ):
                enforced.append("storage_bytes")
                authorized.append("storage_bytes")
            elif strict:
                raise ValueError(
                    f"Strict resource policy rejected unverified storage={requested_storage} "
                    "bytes: storage quota is not enforced by the runtime/provider."
                )
            else:
                advisory.append("storage_bytes")
    else:
        max_cpu_threads = affinity_count
        max_dataloader_workers = max(0, affinity_count - 1)

    return EffectiveResourceGrant(
        accelerator=resolved_accelerator,
        physical_tokens=selected_tokens,
        local_indices=local_indices,
        cpu_affinity=affinity,
        max_cpu_threads=max_cpu_threads,
        max_dataloader_workers=max_dataloader_workers,
        memory_limit_mb=memory_limit_mb,
        enforced=tuple(enforced),
        advisory=tuple(advisory),
        authorized=tuple(authorized),
        observed=dict(observed_resources or {}),
    )


__all__ = [
    "DISABLED_GPU_TOKENS",
    "EffectiveResourceGrant",
    "parse_visible_gpu_tokens",
    "resolve_effective_resource_grant",
    "restrict_effective_grant",
]
