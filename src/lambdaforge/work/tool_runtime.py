"""Public isolated-runtime handles: prepared packages, explicit files, no nested Work runner."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

from lambdaforge.controlplane.EnvironmentPublication import PUBLICATION_CONTRACT
from lambdaforge.controlplane.NativeLibraryPolicy import NativeLibraryPolicy
from lambdaforge.controlplane.TlsTrust import TlsTrust
from lambdaforge.controlplane.ToolRuntimeService import (
    validate_verification,
    verification_code,
    verification_policy,
)
from lambdaforge.runtime.CrossProcessFileLock import CrossProcessFileLock
from lambdaforge.work.tools import ToolResult, ToolService


class IsolatedToolRuntime:
    """Execute a named immutable tool with the enclosing Work's grants and logs."""

    def __init__(self, binding: Mapping[str, Any], owner: ToolService) -> None:
        self.binding = dict(binding)
        self.name = str(binding["name"])
        self.manager = str(binding.get("manager", "python"))
        self.python = Path(str(binding["python"])).absolute() if self.manager == "python" else None
        self.prefix = self.python.parent.parent if self.python else Path(str(binding["prefix"]))
        self.cache_root = self.prefix.parent.parent
        self.owner = owner
        self._verified = False
        environment = NativeLibraryPolicy.isolated_environment(os.environ)
        for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV"):
            environment.pop(key, None)
        environment["PYTHONNOUSERSITE"] = "1"
        if self.manager == "conda":
            environment["CONDA_PREFIX"] = str(self.prefix)
            environment.pop("LD_PRELOAD", None)
            environment.pop("DYLD_INSERT_LIBRARIES", None)
            library = self.prefix / "lib"
            inherited = [
                item
                for item in environment.get("LD_LIBRARY_PATH", "").split(os.pathsep)
                if Path(item).is_absolute()
            ]
            environment["LD_LIBRARY_PATH"] = os.pathsep.join(
                dict.fromkeys((str(library), *inherited))
            )
        else:
            environment["VIRTUAL_ENV"] = str(self.prefix)
        trust = TlsTrust.from_mapping(binding.get("tls_trust"))
        if trust is not None:
            for assignment in trust.assignments():
                key, value = assignment.split("=", 1)
                environment[key] = value
        path = os.pathsep.join((str(self.prefix / "bin"), "/usr/local/bin", "/usr/bin", "/bin"))
        self._runner = ToolService(
            owner._log,
            max_threads=owner._max_threads,
            stop_check=owner._stop_check,
            environment=environment,
            search_path=path,
        )

    @classmethod
    def load(cls, name: str, owner: ToolService) -> IsolatedToolRuntime:
        configured = os.environ.get("LAMBDAFORGE_TOOL_RUNTIMES_PATH")
        if configured:
            source = Path(configured)
        else:
            from lambdaforge.controlplane.ClusterCatalog import ClusterCatalog
            from lambdaforge.ProjectContext import ProjectContext

            project = ProjectContext.discover(owner._source_dir or Path.cwd())
            profile = ClusterCatalog.load(project=project).get("local")
            assert profile.storage is not None
            source = Path(profile.storage.state_root) / "tool-runtimes.json"
        cluster = os.environ.get("LAMBDAFORGE_CLUSTER", "local")
        hint = (
            f"Run lf clusters bootstrap {cluster} --project . after declaring tool_runtimes.{name}."
        )
        if source.is_symlink() or not source.is_file() or source.stat().st_size > 1024**2:
            raise RuntimeError(f"Isolated tool runtime {name!r} is not prepared. {hint}")
        document = json.loads(source.read_text())
        if document.get("tool_registry_version") != 1 or name not in document.get("runtimes", {}):
            raise RuntimeError(f"Missing declared isolated tool runtime {name!r}. {hint}")
        binding = document["runtimes"][name]
        if binding.get("name") != name:
            raise ValueError("Isolated tool binding identity is corrupt.")
        if not configured:
            from lambdaforge.controlplane.ToolRuntimeSpecification import ToolRuntimeSpecification

            specs = {spec.name: spec for spec in ToolRuntimeSpecification.discover(project.root)}
            spec = specs.get(name)
            if spec is None or spec.contract_id != binding["contract_id"]:
                raise RuntimeError(f"Tool declaration changed or is missing. {hint}")
            if {k: v["sha256"] for k, v in spec.descriptor()["entrypoints"].items()} != {
                k: v["sha256"] for k, v in binding["entrypoints"].items()
            }:
                raise RuntimeError(f"Tool entrypoint source changed. {hint}")
        instance = cls(binding, owner)
        instance._check_receipt()
        with owner._lock:
            owner._runtime_provenance[name] = {
                "name": f"isolated:{name}",
                "path": str(instance.python or instance.prefix),
                "version": str(binding["policy"].get("python", binding["resolution_id"])),
                "runtime_identity": str(binding["environment_id"]),
                "resolution_identity": str(binding["resolution_id"]),
                "declaration_identity": str(binding["contract_id"]),
                **(
                    {"manager": "conda", "native_environment": binding["native_environment"]}
                    if instance.manager == "conda"
                    else {}
                ),
            }
        return instance

    def _check_receipt(self) -> None:
        if (
            not self.prefix.is_absolute()
            or ".." in self.prefix.parts
            or self.prefix.parent.name != "environments"
            or not self.prefix.name.startswith("env-tool-")
            or any(value in str(self.prefix) for value in (os.pathsep, "\r", "\n", "\0"))
        ):
            raise ValueError("Isolated runtime interpreter is outside a native tool environment.")
        if any(path.is_symlink() for path in (self.prefix, *self.prefix.parents)):
            raise ValueError("Isolated runtime prefix must not traverse symlinks.")
        marker = self.prefix / ".lambdaforge-environment.json"
        if (
            marker.is_symlink()
            or not marker.is_file()
            or (self.python is not None and not self.python.is_file())
        ):
            target = self.binding.get("cluster", os.environ.get("LAMBDAFORGE_CLUSTER", "local"))
            raise RuntimeError(
                f"Isolated runtime {self.name!r} is missing. "
                f"Run lf clusters bootstrap {target} --project ."
            )
        record = json.loads(marker.read_text())
        if (
            record.get("layer_kind") != "isolated-tool"
            or record.get("environment_id") != self.binding["environment_id"]
            or record.get("tool_contract") != self.binding["contract_id"]
            or record.get("dependency_resolution_id") != self.binding["resolution_id"]
        ):
            raise ValueError("Isolated runtime receipt does not match its owned binding.")
        if self.manager == "conda" and (
            record.get("manager") != "conda"
            or record.get("publication_contract") != PUBLICATION_CONTRACT
            or record.get("installation_prefix") != str(self.prefix)
            or record.get("native_environment") != self.binding.get("native_environment")
            or self.prefix.name != self.binding.get("environment_id")
        ):
            raise ValueError("Isolated Conda receipt does not match its immutable exact solve.")
        if self.manager == "conda" and not (self.prefix / "lib").resolve().is_relative_to(
            self.prefix
        ):
            raise ValueError("Isolated Conda library directory escaped its prefix.")

    @contextmanager
    def _lease(self) -> Iterator[None]:
        environment = CrossProcessFileLock(
            self.cache_root / f".tool-runtime-use-{self.prefix.name}.lock",
            shared=True,
            timeout_seconds=10,
            poll_interval_seconds=0.05,
        )
        with ExitStack() as leases:
            leases.enter_context(environment)
            if self.manager == "python":
                leases.enter_context(self._code_lease())
            yield

    def _code_lease(self) -> CrossProcessFileLock:
        code_id = self.binding["entrypoint_bundle_id"]
        if (
            not isinstance(code_id, str)
            or not code_id.startswith("tool-code-")
            or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in code_id)
        ):
            raise ValueError("Unsafe isolated tool code bundle identity.")
        return CrossProcessFileLock(
            self.cache_root / f".tool-runtime-use-{code_id}.lock",
            shared=True,
            timeout_seconds=10,
            poll_interval_seconds=0.05,
        )

    def resource(self, relative: str | os.PathLike[str]) -> Path:
        """Locate an existing file/directory inside this immutable prefix; treat it as read-only."""
        path = Path(relative)
        if not path.parts or path.is_absolute() or ".." in path.parts:
            raise ValueError("Tool resource paths must be relative and contained in the prefix.")
        with self._lease():
            self._check_receipt()
            resolved = (self.prefix / path).resolve(strict=True)
            if not resolved.is_relative_to(self.prefix) or not (
                resolved.is_dir() or resolved.is_file()
            ):
                raise ValueError("Tool resource escaped its prefix or is not a file/directory.")
            return resolved

    def entrypoint(self, name: str) -> Path:
        """Return an explicitly staged and hash-verified small Python entrypoint."""
        value = self.binding["entrypoints"].get(name)
        if value is None:
            raise ValueError(f"Tool {self.name!r} has no declared entrypoint {name!r}.")
        path = Path(value["path"])
        expected = self.cache_root / "bundles" / self.binding["entrypoint_bundle_id"]
        if path.parent != expected or any(p.is_symlink() for p in (path, *path.parents)):
            raise ValueError("Tool entrypoint escaped its immutable code bundle.")
        if (
            not path.is_file()
            or path.stat().st_size > 1024**2
            or hashlib.sha256(path.read_bytes()).hexdigest() != value["sha256"]
        ):
            raise ValueError(
                "Tool entrypoint bytes are missing or changed; bootstrap/re-stage declared code."
            )
        with self.owner._lock:
            self.owner._runtime_provenance[f"{self.name}:{name}"] = {
                "name": f"isolated:{self.name}:{name}",
                "path": str(path),
                "version": value["sha256"],
                "runtime_identity": str(self.binding["environment_id"]),
            }
        return path

    def preflight(self) -> ToolResult:
        """Verify Python imports/ABI or Conda executables; never install packages or weights."""
        with self._lease():
            self._check_receipt()
            policy = self.binding["policy"]
            if self.manager == "conda":
                for name in self.binding["native_environment"]["required_executables"]:
                    self._conda_executable(name)
                self._verified = True
                return ToolResult(f"{self.name}:preflight", (), 0, "", "", 0.0)
            assert self.python is not None
            cuda = policy.get("torch_cuda", "cpu") != "cpu"
            result = self._runner.run(
                (
                    self.python,
                    "-I",
                    "-c",
                    verification_code(),
                    json.dumps(verification_policy(policy)),
                    str(cuda).lower(),
                ),
                name=f"{self.name}:preflight",
            )
            validate_verification(policy, result.stdout)
            self._verified = True
            return result

    def _conda_executable(self, name: str) -> Path:
        if Path(name).name != name or name in {"", ".", ".."}:
            raise ValueError("Conda tool executables must be bare names from the isolated bin.")
        candidate = self.prefix / "bin" / name
        if (
            not candidate.resolve().is_relative_to(self.prefix)
            or not candidate.is_file()
            or not os.access(candidate, os.X_OK)
        ):
            raise ValueError(
                f"Executable {name!r} is unavailable inside isolated tool {self.name!r}."
            )
        return candidate

    def run(
        self,
        command: Sequence[str | os.PathLike[str]],
        *,
        threads: int | None = None,
        cwd: str | Path | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
        check: bool = True,
    ) -> ToolResult:
        """Run argv from the isolated bin; Python tools may use staged entrypoints."""
        if not command:
            raise ValueError("Tool command cannot be empty.")
        with self._lease():
            self._check_receipt()
            if not self._verified:
                self.preflight()
            values = tuple(os.fspath(value) for value in command)
            if self.manager == "conda":
                if env and any(
                    str(key).upper()
                    in {
                        "LD_LIBRARY_PATH",
                        "LD_PRELOAD",
                        "DYLD_LIBRARY_PATH",
                        "DYLD_INSERT_LIBRARIES",
                        "CONDA_DEFAULT_ENV",
                        "HIP_VISIBLE_DEVICES",
                        "ROCR_VISIBLE_DEVICES",
                        "GPU_DEVICE_ORDINAL",
                    }
                    for key in env
                ):
                    raise ValueError(
                        "Conda tool environment cannot override isolated loader or GPU variables."
                    )
                values = (str(self._conda_executable(values[0])), *values[1:])
            elif values[0] == "python" or Path(values[0]).absolute() == self.python:
                assert self.python is not None
                values = (str(self.python), "-I", *values[1:])
            else:
                candidate = self.prefix / "bin" / values[0]
                if Path(values[0]).name != values[0] or not candidate.is_file():
                    raise ValueError(
                        "Tool executables must be named members of the isolated runtime bin."
                    )
                values = (str(candidate), *values[1:])
            return self._runner.run(
                values,
                name=f"{self.name}:{Path(values[0]).name}",
                threads=threads,
                cwd=cwd,
                env=env,
                timeout=timeout,
                check=check,
            )
