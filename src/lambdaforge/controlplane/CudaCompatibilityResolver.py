"""Remote NVIDIA driver to official PyTorch wheel resolver."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import SpecifierSet

from lambdaforge.controlplane.ClusterProfile import ClusterProfile
from lambdaforge.controlplane.python_runtime import (
    MARKER_ENVIRONMENT_EXPRESSION,
    NoCompatiblePythonRuntimeError,
    PythonRuntime,
    PythonRuntimeRequirements,
)
from lambdaforge.controlplane.TorchInstallationPlan import TorchInstallationPlan
from lambdaforge.controlplane.Transport import Transport


class NoCompatibleTorchWheelError(RuntimeError):
    """Signal that another otherwise valid Python candidate may solve wheel availability."""


class CudaCompatibilityResolver:
    """Select a conservative available PyTorch channel from remote facts."""

    INDEX_ROOT = "https://download.pytorch.org/whl"
    MINOR_COMPATIBILITY_MINIMUM_DRIVER = {
        "cu118": (450, 80),
        "cu121": (525, 0),
        "cu124": (525, 0),
        "cu126": (525, 0),
        "cu128": (525, 0),
        "cu130": (580, 0),
    }
    NATIVE_MINIMUM_DRIVER = {
        "cu118": (520, 61, 5),
        "cu121": (530, 30, 2),
        "cu124": (550, 54, 14),
        "cu126": (560, 28, 3),
        "cu128": (570, 26),
        "cu130": (580, 65, 6),
    }
    MINIMUM_COMPUTE_CAPABILITY = {"cu128": (7, 5), "cu130": (7, 5)}

    def resolve(
        self,
        profile: ClusterProfile,
        transport: Transport,
        *,
        python_executable: str | None = None,
        target_python_version: str | None = None,
    ) -> TorchInstallationPlan:
        """Probe remote Python/GPU facts and resolve one installable exact wheel version."""
        executable = python_executable or profile.python
        python = self._python(profile, transport, executable)
        requirement = PythonRuntimeRequirements.framework()
        if not PythonRuntimeRequirements.compatible(
            target_python_version or python[0], (requirement,)
        ):
            displayed_requirement = requirement.replace(">=", ">= ")
            raise RuntimeError(
                f"LambdaForge requires Python {displayed_requirement}, but "
                f"clusters.{profile.name}.python "
                f"resolves to Python {target_python_version or python[0]}. Configure a "
                "supported cluster Python executable or load the site's Python module before "
                "bootstrap; python.strategy=existing never installs or changes system Python. "
                "Use python.strategy=auto or managed to permit a user-space runtime."
            )
        driver, capabilities = self._nvidia(
            profile,
            transport,
            strict_launcher=profile.pytorch.require_cuda is True,
        )
        has_cuda = driver is not None and bool(capabilities)
        required = profile.pytorch.require_cuda
        require_cuda = has_cuda if required is None else required
        candidates: tuple[str, ...]
        if profile.wheelhouse is not None:
            if require_cuda and not has_cuda:
                raise RuntimeError(
                    "CUDA is required but nvidia-smi did not expose a driver and "
                    "compute capability."
                )
            accelerator = (
                "cpu"
                if profile.pytorch.channel == "cpu"
                else "cuda"
                if profile.pytorch.channel != "auto" or has_cuda
                else "cpu"
            )
            return TorchInstallationPlan(
                "wheelhouse",
                None,
                None,
                accelerator,
                driver,
                capabilities,
                python[0],
                python[1],
                "Offline wheelhouse; installed Torch bytes are part of environment identity.",
                require_cuda and accelerator == "cuda",
            )
        requested = profile.pytorch.channel
        if requested == "cpu":
            if require_cuda:
                raise RuntimeError("pytorch.channel=cpu conflicts with require_cuda=true.")
            candidates = ("cpu",)
        elif requested != "auto":
            if driver is None:
                if required is not False:
                    raise RuntimeError(
                        f"pytorch.channel={requested} cannot be verified without a visible NVIDIA "
                        "driver. On a GPU-less scheduler login host, use require_cuda=false only "
                        "for an administrator-reviewed channel and validate inside an allocation."
                    )
            else:
                self._validate_channel(requested, driver, capabilities)
            candidates = (requested,)
            require_cuda = driver is not None if required is None else required
        elif not has_cuda:
            if require_cuda:
                raise RuntimeError(
                    "CUDA is required but nvidia-smi did not expose a driver and "
                    "compute capability."
                )
            candidates = ("cpu",)
        else:
            assert driver is not None
            candidates = self._automatic_channels(driver, capabilities)
        if target_python_version is None:
            active = self._active_verified_plan(
                profile,
                transport,
                python=python,
                driver=driver,
                capabilities=capabilities,
                candidates=candidates,
                require_cuda=require_cuda,
            )
            if active is not None:
                return active
        failures: list[str] = []
        for channel in candidates:
            index = f"{self.INDEX_ROOT}/{channel}"
            version = self._available_version(
                profile, transport, index, executable, target_python_version=target_python_version
            )
            if version is not None:
                accelerator = "cpu" if channel == "cpu" else "cuda"
                return TorchInstallationPlan(
                    channel,
                    version,
                    index,
                    accelerator,
                    driver,
                    capabilities,
                    python[0],
                    python[1],
                    self._reason(channel, driver, capabilities),
                    require_cuda and accelerator == "cuda",
                )
            failures.append(channel)
        raise NoCompatibleTorchWheelError(
            "No compatible official PyTorch wheel was found for remote Python "
            f"{python[0]} ({python[1]}) in channels {tuple(failures)}. Choose another configured "
            "Python (older clusters commonly need Python 3.10-3.12), set an explicit supported "
            "pytorch.channel, or provide a reviewed target-compatible wheelhouse."
        )

    @staticmethod
    def _active_verified_plan(
        profile: ClusterProfile,
        transport: Transport,
        *,
        python: tuple[str, str],
        driver: str | None,
        capabilities: tuple[str, ...],
        candidates: tuple[str, ...],
        require_cuda: bool,
    ) -> TorchInstallationPlan | None:
        """Reuse a verified immutable environment receipt when all host facts still match."""
        if profile.environment != "managed" or profile.storage is None:
            return None
        pointer = PurePosixPath(profile.storage.state_root) / "active-environment"
        active = transport.run(("cat", str(pointer)))
        if active.returncode or not active.stdout.strip():
            return None
        executable = PurePosixPath(active.stdout.strip())
        marker = executable.parent.parent / ".lambdaforge-environment.json"
        receipt = transport.run(("cat", str(marker)))
        if receipt.returncode:
            return None
        try:
            value = json.loads(receipt.stdout)
            policy = value.get("environment_policy", {})
            raw_plan = policy.get("pytorch", {}) if isinstance(policy, dict) else {}
            plan = TorchInstallationPlan.from_mapping(raw_plan)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            return None
        if (
            plan.channel not in candidates
            or plan.version is None
            or plan.index_url is None
            or plan.python_version != python[0]
            or plan.architecture != python[1]
            or plan.driver_version != driver
            or tuple(plan.compute_capabilities) != capabilities
            or plan.require_cuda != require_cuda
        ):
            return None
        return plan

    @staticmethod
    def _python(profile: ClusterProfile, transport: Transport, executable: str) -> tuple[str, str]:
        result = transport.run(
            (
                *profile.command_prefix,
                executable,
                "-c",
                "import platform,sys; "
                "print(f'{sys.version_info.major}.{sys.version_info.minor}'); "
                "print(platform.machine())",
            )
        )
        lines = result.stdout.strip().splitlines()
        if result.returncode or len(lines) < 2:
            raise RuntimeError(
                "Could not inspect remote Python version/architecture before dependency selection: "
                f"{result.stderr.strip()}"
            )
        return lines[0], lines[1]

    @classmethod
    def _nvidia(
        cls,
        profile: ClusterProfile,
        transport: Transport,
        *,
        strict_launcher: bool = False,
    ) -> tuple[str | None, tuple[str, ...]]:
        command = (
            "nvidia-smi",
            "--query-gpu=driver_version,compute_cap",
            "--format=csv,noheader,nounits",
        )
        cpu_only = profile.pytorch.require_cuda is False
        result = transport.run(command if cpu_only else profile.gpu_access.wrap(command))
        if result.returncode:
            visible = transport.run(
                ("nvidia-smi", "-L") if cpu_only else profile.gpu_access.wrap(("nvidia-smi", "-L"))
            )
            if visible.returncode == 0 and visible.stdout.strip():
                raise RuntimeError(
                    "NVIDIA GPUs are visible but driver/compute capability could not be queried "
                    "safely. Set an explicit reviewed pytorch.channel or provide a wheelhouse."
                )
            if (
                strict_launcher
                and profile.gpu_access.effective_mode(profile.scheduler) == "command"
            ):
                detail = (
                    result.stderr.strip()
                    or visible.stderr.strip()
                    or result.stdout.strip()
                    or visible.stdout.strip()
                    or "the launcher returned a non-zero status without output"
                )
                raise RuntimeError(
                    "The configured site GPU launcher failed before CUDA could be inspected: "
                    f"{detail[-1200:]}. The launcher must establish the allocation and export "
                    "CUDA_VISIBLE_DEVICES; LambdaForge will not fall back to CPU or guess physical "
                    "GPU indices."
                )
            return None, ()
        drivers: set[str] = set()
        capabilities: set[str] = set()
        for line in result.stdout.splitlines():
            values = tuple(item.strip() for item in line.split(","))
            if len(values) != 2 or re.fullmatch(r"\d+(?:\.\d+)+", values[0]) is None:
                continue
            if re.fullmatch(r"\d+\.\d+", values[1]) is None:
                continue
            drivers.add(values[0])
            capabilities.add(values[1])
        if not drivers or not capabilities:
            raise RuntimeError(
                "nvidia-smi returned GPU rows but no parseable driver/compute capability. Set an "
                "explicit reviewed pytorch.channel or provide a wheelhouse."
            )
        driver = min(drivers, key=cls._version)
        return driver, tuple(sorted(capabilities, key=cls._version))

    def _available_version(
        self,
        profile: ClusterProfile,
        transport: Transport,
        index_url: str,
        executable: str,
        *,
        target_python_version: str | None = None,
    ) -> str | None:
        target_options = (
            ("--python-version", target_python_version) if target_python_version is not None else ()
        )
        result = transport.run(
            (
                *profile.command_prefix,
                executable,
                "-m",
                "pip",
                "index",
                "versions",
                "torch",
                "--index-url",
                index_url,
                "--disable-pip-version-check",
                *target_options,
            )
        )
        if result.returncode:
            return None
        match = re.search(r"Available versions:\s*([^\r\n]+)", result.stdout + result.stderr)
        if match is None:
            return None
        versions = tuple(item.strip() for item in match.group(1).split(",") if item.strip())
        return versions[0] if versions else None

    def _automatic_channels(self, driver: str, capabilities: Sequence[str]) -> tuple[str, ...]:
        version = self._version(driver)
        minimum_capability = min((self._version(item) for item in capabilities), default=(0,))
        if minimum_capability < (7, 0):
            if version < self.MINOR_COMPATIBILITY_MINIMUM_DRIVER["cu118"]:
                raise RuntimeError(
                    f"NVIDIA driver {driver} is below the documented cu118 minor-compatibility "
                    "floor. Use a reviewed existing environment or upgrade the driver."
                )
            return ("cu118",)
        compatible = tuple(
            channel
            for channel in ("cu130", "cu128", "cu126", "cu124", "cu121", "cu118")
            if version >= self.NATIVE_MINIMUM_DRIVER[channel]
            and minimum_capability >= self.MINIMUM_COMPUTE_CAPABILITY.get(channel, (0,))
        )
        if compatible:
            return compatible
        if version >= self.MINOR_COMPATIBILITY_MINIMUM_DRIVER["cu118"]:
            return ("cu118",)
        raise RuntimeError(
            f"NVIDIA driver {driver} is below the documented cu118 minor-compatibility floor. "
            "Use a reviewed existing environment or upgrade the driver."
        )

    def _validate_channel(self, channel: str, driver: str, capabilities: Sequence[str]) -> None:
        minimum = self.MINOR_COMPATIBILITY_MINIMUM_DRIVER[channel]
        if self._version(driver) < minimum:
            raise RuntimeError(
                f"pytorch.channel={channel} requires NVIDIA driver >= {minimum[0]}.{minimum[1]}, "
                f"but the cluster reports {driver}."
            )
        compute_minimum = self.MINIMUM_COMPUTE_CAPABILITY.get(channel, (0,))
        if min(self._version(item) for item in capabilities) < compute_minimum:
            raise RuntimeError(
                f"pytorch.channel={channel} is not selected safely for compute capability "
                f"{tuple(capabilities)}; use cu118 or a reviewed wheelhouse."
            )

    @staticmethod
    def _reason(channel: str, driver: str | None, capabilities: Sequence[str]) -> str:
        if channel == "cpu":
            return "No compatible NVIDIA devices were detected or CPU was explicitly selected."
        return (
            f"Selected {channel} for NVIDIA driver {driver} and compute capabilities "
            f"{tuple(capabilities)}; the exact wheel exists for the configured remote Python."
        )

    @staticmethod
    def _version(value: str) -> tuple[int, ...]:
        """Parse a dotted numeric NVIDIA version for deterministic comparisons."""
        return tuple(int(item) for item in value.split("."))


def _normalize_dist_name(name: str) -> str:
    """Normalize a PEP 503 Python distribution name."""
    return re.sub(r"[-_.]+", "-", name.strip()).lower()


def _parse_requirement(raw: str) -> Requirement | None:
    """Parse one PEP 508 requirement or a plain requirements.txt entry."""
    line = raw.strip()
    if not line or line.startswith("#") or line.startswith("-"):
        return None
    # Strip inline comments in requirements.txt lines
    if " #" in line:
        line = line.split(" #", 1)[0].strip()
    try:
        return Requirement(line)
    except InvalidRequirement:
        return None


def _requirement_applies(
    req: Requirement, *, active_extras: frozenset[str], environment: Mapping[str, str]
) -> bool:
    """Evaluate the base environment and each requested extra using PEP 508 semantics."""
    return req.marker is None or any(
        req.marker.evaluate({**environment, "extra": extra})
        for extra in ("", *active_extras)
    )


class UnresolvedDependencyMetadataError(RuntimeError):
    """The available declarations cannot establish the project's PyTorch requirement."""


def target_requires_pytorch(
    project_root: Path | None,
    profile: ClusterProfile,
    transport: Transport,
    *,
    runtime: PythonRuntime | None = None,
    target_python_version: str | None = None,
) -> bool:
    """Evaluate backend markers against the interpreter selected for preparation."""
    if project_root is None:
        return False
    if runtime is not None and not runtime.ready:
        raise ValueError("PyTorch dependency inspection requires a ready target runtime.")
    environment = runtime.marker_environment if runtime is not None else None
    if environment is None:
        executable = runtime.executable if runtime is not None else profile.python
        result = transport.run(
            (
                *profile.command_prefix,
                executable,
                "-c",
                "import json,os,platform,sys;"
                f"print(json.dumps({MARKER_ENVIRONMENT_EXPRESSION}))",
            ),
            timeout=15,
        )
        if result.returncode:
            raise RuntimeError(f"Could not inspect target runtime markers: {result.stderr.strip()}")
        try:
            environment = json.loads(result.stdout.strip().splitlines()[-1])
        except (IndexError, ValueError) as error:
            raise RuntimeError(
                "Target runtime returned invalid marker environment metadata."
            ) from error
    from packaging.markers import default_environment

    if not isinstance(environment, Mapping) or any(
        not isinstance(environment.get(key), str) for key in default_environment()
    ):
        raise RuntimeError("Target runtime did not report all required PEP 508 marker values.")
    if target_python_version is not None:
        required = (
            PythonRuntimeRequirements.framework(), PythonRuntimeRequirements.project(project_root)
        )
        if not PythonRuntimeRequirements.compatible(target_python_version, required):
            raise NoCompatiblePythonRuntimeError(
                f"Native environment selected Python {target_python_version}, "
                f"which does not satisfy {required}."
            )
        # The validated native plan shares the target platform and Python ABI minor.
        environment = {
            **environment,
            "python_full_version": target_python_version,
            "implementation_version": target_python_version,
            "python_version": ".".join(target_python_version.split(".")[:2]),
        }
    return project_requires_pytorch(
        project_root,
        metadata_roots=(profile.wheelhouse,) if profile.wheelhouse is not None else (),
        marker_environment=environment,
    )


def _lookup_requires_dist(
    dist_name: str,
    *,
    specifier: SpecifierSet,
    metadata_roots: Sequence[Path],
) -> tuple[str, ...] | None:
    """Find Requires-Dist declarations for a matching version of the distribution.

    Matches wheel/project/installed versions against ``specifier`` rather than assuming
    the first wheel in a directory satisfies the requested version constraints.
    """
    import importlib.metadata
    import zipfile
    from email.parser import BytesParser

    from packaging.version import InvalidVersion, Version

    normalized = _normalize_dist_name(dist_name)

    def _version_matches(raw_ver: str | None) -> bool:
        if not specifier:
            return True
        if not raw_ver:
            return False
        try:
            return bool(specifier.contains(Version(raw_ver), prereleases=True))
        except InvalidVersion:
            return False

    for root in metadata_roots:
        try:
            entries = sorted(root.iterdir())
        except OSError:
            continue
        # Prefer the highest matching version among wheels in this directory.
        matching_wheels: list[tuple[Version, tuple[str, ...]]] = []
        for wheel_path in entries:
            if wheel_path.suffix != ".whl":
                continue
            parts = wheel_path.name.split("-")
            if len(parts) < 2 or _normalize_dist_name(parts[0]) != normalized:
                continue
            try:
                with zipfile.ZipFile(wheel_path) as archive:
                    meta_names = [
                        n for n in archive.namelist() if n.endswith(".dist-info/METADATA")
                    ]
                    if not meta_names:
                        continue
                    metadata = BytesParser().parsebytes(archive.read(meta_names[0]))
                    if _normalize_dist_name(metadata.get("Name", "")) != normalized:
                        continue
                    wheel_ver = metadata.get("Version", parts[1])
                    if not _version_matches(wheel_ver):
                        continue
                    reqs = tuple(metadata.get_all("Requires-Dist", ()))
                    matching_wheels.append((Version(wheel_ver), reqs))
            except (OSError, zipfile.BadZipFile, InvalidVersion):
                continue
        if matching_wheels:
            matching_wheels.sort(key=lambda item: item[0], reverse=True)
            return matching_wheels[0][1]

        # 2. Inspect pyproject.toml in root or direct children (workspace siblings)
        candidates = (root / "pyproject.toml", *(child / "pyproject.toml" for child in entries))
        for pyproject in candidates:
            import tomli

            try:
                with pyproject.open("rb") as stream:
                    doc = tomli.load(stream)
            except (OSError, ValueError):
                continue
            proj = doc.get("project", {})
            if _normalize_dist_name(str(proj.get("name", ""))) != normalized:
                continue
            if {"dependencies", "optional-dependencies"} & set(proj.get("dynamic", ())):
                continue
            proj_ver = proj.get("version")
            if proj_ver is not None and not _version_matches(str(proj_ver)):
                continue
            reqs_list: list[str] = [
                str(item) for item in proj.get("dependencies", ()) if str(item).strip()
            ]
            opt = proj.get("optional-dependencies", {})
            if isinstance(opt, dict):
                for extra_name, extra_deps in opt.items():
                    if isinstance(extra_deps, (list, tuple)):
                        for dep in extra_deps:
                            requirement, separator, marker = dep.partition(";")
                            extra_marker = f'extra == "{extra_name}"'
                            if separator:
                                extra_marker = f"({marker.strip()}) and {extra_marker}"
                            reqs_list.append(f"{requirement.strip()}; {extra_marker}")
            return tuple(reqs_list)

    # 3. Installed distribution metadata matching specifier
    try:
        dist = importlib.metadata.distribution(normalized)
        if _version_matches(dist.version):
            return tuple(dist.requires or ())
    except (importlib.metadata.PackageNotFoundError, OSError):
        pass
    return None


def _collect_project_requirements(
    root: Path, *, project: Mapping[str, Any], environment: Mapping[str, str]
) -> tuple[Requirement, ...]:
    """Collect active requirements declared in the project and requirements.txt."""
    pyproject = root / "pyproject.toml"
    if "dependencies" in project.get("dynamic", ()):
        raise UnresolvedDependencyMetadataError(f"Dynamic project dependencies: {pyproject}")
    requirements = list(project.get("dependencies", ()))
    try:
        requirements.extend((root / "requirements.txt").read_text(encoding="utf-8").splitlines())
    except FileNotFoundError:
        pass
    except (OSError, UnicodeError) as error:
        raise UnresolvedDependencyMetadataError(
            f"Cannot read {root / 'requirements.txt'}."
        ) from error
    return tuple(
        req for line in requirements
        if (req := _parse_requirement(line)) is not None
        and _requirement_applies(req, active_extras=frozenset(), environment=environment)
    )


def project_requires_pytorch(
    project_root: str | Path | None,
    *,
    metadata_roots: Sequence[str | Path] = (),
    target_python_version: str | None = None,
    target_platform: str | None = None,
    marker_environment: Mapping[str, str] | None = None,
) -> bool:
    """Return whether a consumer project requires PyTorch directly or transitively.

    Uses standard ``packaging.requirements.Requirement`` and ``Marker.evaluate``
    against the target runtime environment so impossible markers (e.g.,
    ``torch; python_version < "3.0"``) never trigger PyTorch preparation, and
    matches wheel versions against requested specifiers.

    A GPU resource request alone NEVER implies PyTorch.
    """
    if project_root is None:
        return False
    import tomli
    from packaging.markers import default_environment

    root = Path(project_root)
    pyproject = root / "pyproject.toml"
    try:
        with pyproject.open("rb") as stream:
            document = tomli.load(stream)
    except FileNotFoundError:
        document = {}
    except (OSError, ValueError) as error:
        raise UnresolvedDependencyMetadataError(
            f"Cannot read project metadata at {pyproject}."
        ) from error
    lf_cfg = document.get("tool", {}).get("lambdaforge", {})
    if not isinstance(lf_cfg, dict):
        raise UnresolvedDependencyMetadataError(f"Invalid [tool.lambdaforge] in {pyproject}.")
    if isinstance(lf_cfg.get("pytorch"), bool):
        return bool(lf_cfg["pytorch"])
    backends = lf_cfg.get("backends", ())
    if isinstance(backends, (list, tuple)) and any(
        str(value).strip().lower() in {"pytorch", "torch"} for value in backends
    ):
        return True

    environment: Mapping[str, str]
    if marker_environment is not None:
        environment = marker_environment
    else:
        env = {key: str(value) for key, value in default_environment().items()}
        if target_python_version:
            env["python_version"] = ".".join(target_python_version.strip().split(".")[:2])
            env["python_full_version"] = target_python_version.strip()
        if target_platform:
            env["sys_platform"] = target_platform.strip()
        environment = env
    # Prefer explicit wheelhouse metadata, then nearby source and installed metadata.
    search_roots = list(
        dict.fromkeys([*(Path(p) for p in metadata_roots), root.parent, Path(__file__).parents[4]])
    )
    queue = list(
        _collect_project_requirements(
            root, project=document.get("project", {}), environment=environment
        )
    )
    visited: set[tuple[str, frozenset[str], str]] = set()
    unresolved: list[str] = []
    max_nodes = 128

    while queue and len(visited) < max_nodes:
        req = queue.pop(0)
        dist_name = _normalize_dist_name(req.name)
        extras = frozenset(req.extras)
        key = (dist_name, extras, str(req.specifier))
        if key in visited:
            continue
        visited.add(key)
        if dist_name in {"torch", "pytorch"}:
            return True
        metadata = _lookup_requires_dist(
            dist_name, specifier=req.specifier, metadata_roots=search_roots
        )
        if metadata is None:
            unresolved.append(str(req))
            continue
        for raw_req in metadata:
            child = _parse_requirement(raw_req)
            if child is None:
                unresolved.append(f"{req.name} Requires-Dist {raw_req!r}")
            elif _requirement_applies(child, active_extras=extras, environment=environment):
                if _normalize_dist_name(child.name) in {"torch", "pytorch"}:
                    return True
                child_key = (
                    _normalize_dist_name(child.name), frozenset(child.extras), str(child.specifier)
                )
                if child_key not in visited:
                    queue.append(child)
    if queue or unresolved:
        details = ", ".join(sorted(set(unresolved)))
        if queue:
            details += f" (inspection limit of {max_nodes} requirements reached)"
        raise UnresolvedDependencyMetadataError(
            f"Cannot determine the PyTorch requirement for {root}: unresolved dependency "
            f"metadata for {details}. Supply matching metadata (for example via the wheelhouse) "
            "or declare the backend explicitly with [tool.lambdaforge] pytorch."
        )
    return False
