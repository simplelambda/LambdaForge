"""Pinned read-only historical evidence, distinct from independent scientific products."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from lambdaforge.ImmutableJson import FrozenJsonMapping
from lambdaforge.ProjectContext import ProjectContext
from lambdaforge.work.result_projection import attempt_path, curves, owned, projection, read_mapping

RESULT_LOCATIONS = "LAMBDAFORGE_RESULT_LOCATIONS"
controller_result_resolver: ContextVar[Callable[[Any, Path], tuple[ResultInput, Path]] | None] = (
    ContextVar("controller_result_resolver", default=None)
)


@contextmanager
def hold_native_result_locations() -> Iterator[None]:
    """Hold source evidence against concurrent provider compaction or deletion."""
    from lambdaforge.runtime.CrossProcessFileLock import CrossProcessFileLock

    locations = json.loads(os.environ.get(RESULT_LOCATIONS, "{}"))
    with ExitStack() as holders:
        for directory in sorted(set(locations.values())):
            root = Path(directory)
            if not root.name.startswith("execution-"):
                continue  # Portable imports have their own reference protection.
            lock = owned(root, ".controller.lock")
            holders.enter_context(
                CrossProcessFileLock(
                    lock, shared=True, timeout_seconds=1.0, poll_interval_seconds=0.05, create=False
                )
            )
        yield


def _digest(value: Mapping[str, Any]) -> str:
    raw = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True, slots=True)
class ResultRequirement:
    """Human selector before resolution; exact immutable evidence identity after pinning."""

    execution: str
    run: str | None = None
    attempt: int | None = None
    evidence_id: str | None = None
    artifacts: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (
            not isinstance(self.execution, str)
            or not self.execution.strip()
            or len(self.execution) > 256
        ):
            raise ValueError("Result input requires a non-empty historical Execution selector.")
        if self.run is not None and (
            not isinstance(self.run, str) or not re.fullmatch(r"run-[A-Za-z0-9_-]+", self.run)
        ):
            raise ValueError("Result input Run must be an exact native Run ID.")
        if self.attempt is not None and (
            type(self.attempt) is not int or self.attempt < 1 or self.run is None
        ):
            raise ValueError("Result input Attempt requires a positive integer and exact Run.")
        if self.evidence_id is not None and (
            not isinstance(self.evidence_id, str)
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", self.evidence_id)
        ):
            raise ValueError("Result input evidence_id must be an exact SHA-256 identity.")
        if (
            not isinstance(self.artifacts, (list, tuple))
            or any(not isinstance(name, str) or not name.strip() for name in self.artifacts)
            or len(set(self.artifacts)) != len(self.artifacts)
        ):
            raise ValueError("Result artifacts must be a list of unique registered names.")
        object.__setattr__(self, "artifacts", tuple(sorted(self.artifacts)))

    @classmethod
    def from_mapping(cls, value: Any) -> ResultRequirement:
        if (
            not isinstance(value, Mapping)
            or set(value) - {"execution", "run", "attempt", "evidence_id", "artifacts"}
            or "execution" not in value
        ):
            raise ValueError("Result input requires {result: {execution: NAME_OR_ID}}.")
        return cls(**dict(value))

    def to_dict(self) -> dict[str, Any]:
        values: dict[str, Any] = {
            key: value
            for key, value in (
                ("execution", self.execution),
                ("run", self.run),
                ("attempt", self.attempt),
                ("evidence_id", self.evidence_id),
            )
            if value is not None
        }
        if self.artifacts:
            values["artifacts"] = list(self.artifacts)
        return values


@dataclass(frozen=True, slots=True)
class ResultInput:
    """Immutable metadata; selected artifact access verifies bytes explicitly.

    Evidence is not promoted: removing the producer can make this dependency unavailable.
    Use ProductInput for independent model/report bytes that must outlive their Execution.
    Imported evidence remains read-only and is never executable recovery.
    """

    requirement: ResultRequirement
    metadata: Mapping[str, Any]
    configuration: Mapping[str, Any]
    _root: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", FrozenJsonMapping(self.metadata))
        object.__setattr__(self, "configuration", FrozenJsonMapping(self.configuration))

    @property
    def execution_id(self) -> str:
        return str(self.metadata["execution_id"])

    @property
    def evidence_id(self) -> str:
        assert self.requirement.evidence_id is not None
        return self.requirement.evidence_id

    @property
    def selected(self) -> Mapping[str, Any]:
        return self.select_run()

    @property
    def runs(self) -> tuple[Mapping[str, Any], ...]:
        """Latest Attempt per logical Run, or the exact declared Run/Attempt."""
        from lambdaforge.work.result_projection import dependency_runs

        return tuple(dependency_runs(self.metadata, self.requirement.run, self.requirement.attempt))

    def select_run(
        self, run_id: str | None = None, *, seed: int | None = None, attempt: int | None = None
    ) -> Mapping[str, Any]:
        """Require one exact match. No metric ranking or implicit choice among Runs."""
        if attempt is not None and (type(attempt) is not int or attempt < 1):
            raise ValueError("Historical Attempt must be a positive integer.")
        if attempt is not None and self.requirement.attempt not in {None, attempt}:
            raise ValueError("Attempt is outside this declared ResultInput.")
        from lambdaforge.work.result_projection import dependency_runs

        rows = [
            row
            for row in dependency_runs(
                self.metadata,
                self.requirement.run,
                self.requirement.attempt if attempt is None else attempt,
            )
            if (run_id is None or row["run_id"] == run_id)
            and (seed is None or row.get("seed") == seed)
        ]
        if not rows:
            raise KeyError("The selected historical Run/Attempt has no persisted evidence.")
        if len(rows) != 1:
            raise ValueError("Select an exact Run; multiple historical Runs match this selector.")
        return rows[0]

    @property
    def metrics(self) -> Mapping[str, Any]:
        return self.selected.get("metrics", FrozenJsonMapping({}))

    @property
    def result(self) -> Any:
        return self.selected.get("result")

    @property
    def outputs(self) -> Mapping[str, Any]:
        return self.selected.get("outputs", FrozenJsonMapping({}))

    def metric_curves(self, *, points: int = 200) -> Mapping[str, Any]:
        self.verify()
        return FrozenJsonMapping(curves(attempt_path(self._root, self.selected), points=points))

    def verify(self) -> None:
        """Detect changed authoritative evidence after preview/pinning, without substitution."""
        persisted = read_mapping(owned(self._root, "result.json"), aggregate=True)
        configuration = read_mapping(owned(self._root, "configuration.json"))
        if _digest({"result": persisted, "configuration": configuration}) != self.evidence_id:
            raise ValueError(
                "Historical result evidence changed after it was pinned; reselect explicitly."
            )

    def _file(
        self, name: str, run_id: str | None, attempt: int | None
    ) -> tuple[Path, Mapping[str, Any]]:
        if self.requirement.artifacts and name not in self.requirement.artifacts:
            raise KeyError(f"Artifact {name!r} was not declared in this ResultInput.")
        self.verify()
        selected = self.select_run(run_id, attempt=attempt)
        descriptors = [item for item in selected.get("artifacts", ()) if item["name"] == name]
        if len(descriptors) != 1:
            raise KeyError(f"No unique registered artifact {name!r} in the selected Attempt.")
        descriptor = descriptors[0]
        return owned(attempt_path(self._root, selected), descriptor["path"]), descriptor

    def artifact(self, name: str, *, run_id: str | None = None, attempt: int | None = None) -> Path:
        """Verify exactly the chosen retained file/directory; never load other artifacts."""
        from lambdaforge.work.managed import fingerprint

        path, descriptor = self._file(name, run_id, attempt)
        if not path.exists():
            raise FileNotFoundError(
                f"Historical artifact {name!r} is not retained; use a published ProductInput."
            )
        if fingerprint(path) != (descriptor["sha256"], descriptor["size_bytes"]):
            raise ValueError(f"Historical artifact content differs: {name}.")
        return path

    def open_artifact(
        self, name: str, *, run_id: str | None = None, attempt: int | None = None
    ) -> BinaryIO:
        """Return an open read-only file verified on the same descriptor; caller closes it."""
        import stat

        path, descriptor = self._file(name, run_id, attempt)
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        descriptor_fd = os.open(path, flags)
        try:
            before = os.fstat(descriptor_fd)
            if not stat.S_ISREG(before.st_mode):
                raise ValueError(
                    "open_artifact requires a regular file; use artifact() for directories."
                )
            handle = os.fdopen(descriptor_fd, "rb")
        except BaseException:
            os.close(descriptor_fd)
            raise
        try:
            digest = hashlib.sha256(path.name.encode("utf-8") + b"\0")
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
            after = os.fstat(handle.fileno())
            if (digest.hexdigest(), before.st_size) != (
                descriptor["sha256"],
                descriptor["size_bytes"],
            ) or (before.st_mtime_ns, before.st_ctime_ns, before.st_size) != (
                after.st_mtime_ns,
                after.st_ctime_ns,
                after.st_size,
            ):
                raise ValueError(f"Historical artifact content differs: {name}.")
            handle.seek(0)
            return handle
        except BaseException:
            handle.close()
            raise


def resolve_result_input(
    value: Any, source_dir: Path, *, results_root: Path | None = None
) -> tuple[ResultInput, Path]:
    """Resolve known native/imported records only, never arbitrary historical directories."""
    from lambdaforge.work.ResultStore import ResultStore

    resolver = controller_result_resolver.get()
    if results_root is None and resolver is not None:
        return resolver(value, source_dir)
    requirement = ResultRequirement.from_mapping(value)
    locations = os.environ.get(RESULT_LOCATIONS) if results_root is None else None
    if locations is not None and requirement.evidence_id:
        directory = json.loads(locations).get(requirement.evidence_id)
        if directory is not None:
            if not requirement.execution.startswith("execution-"):
                raise ValueError("Worker locations require an exact Execution ID.")
            return resolve_result_directory(requirement, Path(directory), inspect_artifacts=False)
    configured = (
        str(results_root) if results_root else os.environ.get("LAMBDAFORGE_RESULT_INPUT_ROOT")
    )
    if configured is None and os.environ.get("LAMBDAFORGE_EXECUTION_MODE") == "worker":
        raise ValueError(
            "Worker historical evidence root is missing; "
            "explicitly materialize the verified export on the destination."
        )
    root = (
        Path(configured)
        if configured
        else ProjectContext.discover(source_dir).root / ".lambdaforge/runs"
    )
    store = ResultStore(root)
    selected = store.select(requirement.execution)
    if selected.get("already_deleted"):
        raise ValueError(
            "Historical Execution was deleted; choose an independent published product."
        )
    directory = store._evidence_dir(Path(selected["_manifest_path"]))
    return resolve_result_directory(requirement, directory)


def resolve_result_directory(
    requirement: ResultRequirement, directory: Path, *, inspect_artifacts: bool = True
) -> tuple[ResultInput, Path]:
    """Verify one owned Execution located by a trusted store or submission binding."""
    manifest = owned(directory, "result.json")
    persisted = read_mapping(manifest, aggregate=True)
    configuration = read_mapping(owned(directory, "configuration.json"))
    projection(directory, persisted)
    if persisted.get("status") not in {
        "succeeded",
        "failed",
        "completed_with_failures",
        "cancelled",
        "interrupted",
        "pruned",
    }:
        raise ValueError(
            "Historical dependencies require a finalized snapshot, not mutable live evidence."
        )
    evidence_id = _digest({"result": persisted, "configuration": configuration})
    if requirement.evidence_id is not None and requirement.evidence_id != evidence_id:
        raise ValueError("Historical result identity differs from the frozen dependency.")
    if (
        requirement.execution.startswith("execution-")
        and requirement.execution != persisted["execution_id"]
    ):
        raise ValueError("Historical dependency belongs to a different Execution.")
    pinned = ResultRequirement(
        str(persisted["execution_id"]),
        requirement.run,
        requirement.attempt,
        evidence_id,
        requirement.artifacts,
    )
    result = ResultInput(pinned, persisted, configuration, directory)
    if pinned.run is not None:
        projection(directory, persisted, view="outputs", run_id=pinned.run, attempt=pinned.attempt)
    if pinned.artifacts and inspect_artifacts:
        from lambdaforge.work.result_projection import dependency_artifacts

        dependency_artifacts(directory, result.runs, pinned.artifacts)
    return result, manifest


def result_identity(result: ResultInput) -> dict[str, Any]:
    return {
        "result": result.execution_id,
        "evidence_id": result.evidence_id,
        "run": result.requirement.run,
        "attempt": result.requirement.attempt,
        **(
            {"artifacts": list(result.requirement.artifacts)}
            if result.requirement.artifacts
            else {}
        ),
    }
