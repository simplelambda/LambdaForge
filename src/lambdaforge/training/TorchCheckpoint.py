"""Run-owned PyTorch checkpoints for application-defined training loops."""

from __future__ import annotations

import random
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol, cast
from uuid import uuid4

import numpy as np
import torch

from lambdaforge.work.checkpoints import CheckpointCollection
from lambdaforge.work.managed import ManagedFile


class Stateful(Protocol):
    def state_dict(self) -> Mapping[str, Any]: ...
    def load_state_dict(self, state_dict: Any, /) -> Any: ...


@dataclass(frozen=True, slots=True)
class TorchResume:
    """Count of fully committed epochs, and state owned by the application."""

    completed_epochs: int
    application: Any


def _safe(value: Any) -> Any:
    """Limit files to weights-only state; do not serialize arbitrary Python objects."""
    if type(value) in (int, float, str, bool, bytes) or value is None:
        return value
    if type(value) in (torch.Tensor, torch.nn.Parameter):
        return value.detach()
    if type(value) in (list, tuple):
        return type(value)(_safe(item) for item in value)
    if type(value) in (dict, OrderedDict):
        if any(type(key) not in (int, str) for key in value):
            raise TypeError("Checkpoint mapping keys must be integers or strings.")
        result = type(value)((key, _safe(item)) for key, item in value.items())
        if isinstance(value, OrderedDict) and hasattr(value, "_metadata"):
            result._metadata = _safe(value._metadata)
        return result
    raise TypeError(
        f"Unsupported checkpoint state {type(value).__name__}; use tensors and simple containers."
    )


def _epoch(value: Any) -> None:
    if type(value) is not int or value < 0:
        raise ValueError("completed_epochs must be a nonnegative integer.")


class TorchCheckpoint:
    """Store resume state and inference weights independently in Work.checkpoints.

    Save at epoch boundaries (with no outstanding batch/accumulation). The caller constructs
    compatible components first, then restores before creating the next data iterator.
    CUDA RNG is saved only for explicitly supplied CUDA indices, never all visible devices.
    One native Run controller owns writes to each namespace.
    """

    def __init__(
        self, checkpoints: CheckpointCollection, *, namespace: str = "torch-training"
    ) -> None:
        if not isinstance(namespace, str) or not namespace.strip():
            raise ValueError("Checkpoint namespace must be a nonempty relative path.")
        self.checkpoints = checkpoints
        self.namespace = namespace.strip().rstrip("/")
        checkpoints.path(f"{self.namespace}/latest", create_parent=False)

    def _pointer(self, kind: str) -> dict[str, Any] | None:
        row = self.checkpoints.head_reference(f"{self.namespace}/{kind}")
        if row is None:
            return None
        if not row["key"].startswith(f"{self.namespace}/{kind}/"):
            raise ValueError(f"Invalid PyTorch {kind} checkpoint reference.")
        _epoch(row["step"])
        return row

    def _read(self, kind: str) -> dict[str, Any] | None:
        row = self._pointer(kind)
        if row is None:
            return None
        file = self.checkpoints.restore_reference(
            row["key"], sha256=row["sha256"], size_bytes=row["size_bytes"]
        )
        if file is None:
            raise ValueError(f"Referenced PyTorch {kind} checkpoint is missing or altered.")
        payload = torch.load(file.path, map_location="cpu", weights_only=True)
        if (
            not isinstance(payload, dict)
            or payload.get("schema") != f"lambdaforge-torch-{kind}:1"
            or payload.get("completed_epochs") != row["step"]
        ):
            raise ValueError(f"Invalid PyTorch {kind} checkpoint payload.")
        return payload

    def _save(self, kind: str, epoch: int, data: dict[str, Any]) -> ManagedFile:
        _epoch(epoch)
        previous = self._pointer(kind)
        if kind == "latest" and previous is not None and epoch <= previous["step"]:
            raise ValueError("The latest checkpoint must advance completed_epochs.")
        schema = f"lambdaforge-torch-{kind}:1"
        payload = _safe({"schema": schema, "completed_epochs": epoch, **data})
        key = f"{self.namespace}/{kind}/epoch-{epoch}-{uuid4().hex}.pt"
        file = self.checkpoints.file(key, build=lambda path: torch.save(payload, path), step=epoch)
        self.checkpoints.commit_head(f"{self.namespace}/{kind}", file, advance=kind == "latest")
        return file

    @staticmethod
    def _devices(values: tuple[int, ...]) -> tuple[int, ...]:
        if any(type(device) is not int or device < 0 for device in values):
            raise ValueError("Supply explicit nonnegative CUDA indices.")
        if len(set(values)) != len(values):
            raise ValueError("CUDA indices cannot repeat.")
        return tuple(sorted(values))

    def save_latest(
        self,
        completed_epochs: int,
        *,
        model: Stateful,
        optimizer: Stateful,
        scheduler: Stateful | None = None,
        amp: Stateful | None = None,
        generators: Mapping[str, torch.Generator] | None = None,
        cuda_devices: tuple[int, ...] = (),
        application: Any = None,
    ) -> ManagedFile:
        """Commit a restart boundary, preserving global and sampler RNG separately."""
        algorithm, keys, pos, has_gauss, cached = np.random.get_state(legacy=True)
        if algorithm != "MT19937":
            raise ValueError(
                "Use the default NumPy global RNG or save custom state in application."
            )
        return self._save(
            "latest",
            completed_epochs,
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": None if scheduler is None else scheduler.state_dict(),
                "amp": None if amp is None else amp.state_dict(),
                "application": application,
                "rng": {
                    "python": random.getstate(),
                    "numpy": (algorithm, cast(np.ndarray, keys).tolist(), pos, has_gauss, cached),
                    "torch": torch.get_rng_state(),
                    "cuda": {i: torch.cuda.get_rng_state(i) for i in self._devices(cuda_devices)},
                    "generators": {
                        name: (str(value.device), value.get_state())
                        for name, value in (generators or {}).items()
                    },
                },
            },
        )

    def restore_latest(
        self,
        *,
        model: Stateful,
        optimizer: Stateful,
        scheduler: Stateful | None = None,
        amp: Stateful | None = None,
        generators: Mapping[str, torch.Generator] | None = None,
        cuda_devices: tuple[int, ...] = (),
    ) -> TorchResume | None:
        """Return None only when no boundary exists. Restore RNG after all component loads."""
        payload = self._read("latest")
        if payload is None:
            return None
        pending = {"model": model, "optimizer": optimizer, "scheduler": scheduler, "amp": amp}
        if any((obj is None) != (payload[name] is None) for name, obj in pending.items()):
            raise ValueError("Checkpoint components differ from the supplied training loop.")
        rng = payload["rng"]
        supplied = generators or {}
        if rng["generators"].keys() != supplied.keys() or any(
            rng["generators"][name][0] != str(generator.device)
            for name, generator in supplied.items()
        ):
            raise ValueError("Checkpoint sampler generator names or devices differ.")
        if tuple(sorted(rng["cuda"])) != self._devices(cuda_devices):
            raise ValueError("Checkpoint CUDA RNG devices differ.")
        for name, obj in pending.items():
            if obj is not None:
                obj.load_state_dict(payload[name])
        for name, generator in supplied.items():
            generator.set_state(rng["generators"][name][1])
        for device, state in rng["cuda"].items():
            torch.cuda.set_rng_state(state, device)
        algorithm, keys, pos, has_gauss, cached = rng["numpy"]
        np.random.set_state((algorithm, np.array(keys, dtype=np.uint32), pos, has_gauss, cached))
        random.setstate(rng["python"])
        torch.set_rng_state(rng["torch"])
        return TorchResume(payload["completed_epochs"], payload["application"])

    def save_best(self, completed_epochs: int, *, model: Stateful) -> ManagedFile:
        """Store the application-selected inference weights, without replacing latest."""
        return self._save("best", completed_epochs, {"model": model.state_dict()})

    def restore_best(self, *, model: Stateful) -> int | None:
        """Restore just inference weights, without modifying optimizer state or RNG."""
        payload = self._read("best")
        if payload is None:
            return None
        model.load_state_dict(payload["model"])
        return int(payload["completed_epochs"])
