"""Local coordinator for materialization, staging and job submission."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from lambdaforge.configuration.ConfigurationDescriptor import ConfigurationDescriptor
from lambdaforge.controlplane.CacheBuildLease import CacheBuildLease
from lambdaforge.controlplane.ClusterCatalog import ClusterCatalog
from lambdaforge.controlplane.ClusterProfile import ClusterProfile
from lambdaforge.controlplane.ControlPlaneFactory import ControlPlaneFactory
from lambdaforge.controlplane.CudaCompatibilityResolver import (
    CudaCompatibilityResolver,
    NoCompatibleTorchWheelError,
    target_requires_pytorch,
)
from lambdaforge.controlplane.ExecutionBundle import ExecutionBundle
from lambdaforge.controlplane.ExecutionBundleBuilder import ExecutionBundleBuilder
from lambdaforge.controlplane.jobs import JobHandle
from lambdaforge.controlplane.JobService import JobService
from lambdaforge.controlplane.NativeEnvironment import (
    NativeEnvironmentPlan,
    NativeEnvironmentPlanner,
    NativeEnvironmentSpecification,
)
from lambdaforge.controlplane.NativeLibraryPolicy import NativeLibraryPolicy
from lambdaforge.controlplane.PreparedWork import PreparedWork
from lambdaforge.controlplane.python_runtime import (
    NoCompatiblePythonRuntimeError,
    PythonRuntime,
    PythonRuntimePolicy,
    PythonRuntimeRequirements,
)
from lambdaforge.controlplane.PythonRuntimeResolver import PythonRuntimeResolver
from lambdaforge.controlplane.StorageService import StorageService
from lambdaforge.controlplane.TargetCapacity import check_target_capacity
from lambdaforge.controlplane.TlsTrust import TlsTrust
from lambdaforge.controlplane.TorchInstallationPolicy import TorchInstallationPolicy
from lambdaforge.controlplane.Transport import Transport
from lambdaforge.execution.ConfigurationResourceResolver import ConfigurationResourceResolver
from lambdaforge.execution.ResourceRequest import ResourceRequest
from lambdaforge.work.managed import (
    CANONICAL_FINGERPRINT_ALGORITHM,
    LEGACY_FINGERPRINT_ALGORITHM,
)

if TYPE_CHECKING:
    from lambdaforge.controlplane.ResultDependencyPlanner import ResultDependencyPlanner


class ControlPlane:
    """Coordinate remote execution while reusing the ordinary LambdaForge CLI remotely."""

    def __init__(
        self,
        catalog: ClusterCatalog | None = None,
        jobs: JobService | None = None,
        bundles: ExecutionBundleBuilder | None = None,
        factory: ControlPlaneFactory | None = None,
        cuda_resolver: CudaCompatibilityResolver | None = None,
        runtime_resolver: PythonRuntimeResolver | None = None,
        native_planner: NativeEnvironmentPlanner | None = None,
    ) -> None:
        self.catalog = catalog or ClusterCatalog.load()
        self.factory = factory or ControlPlaneFactory()
        self.jobs = jobs or JobService(self.catalog, factory=self.factory)
        self.bundles = bundles or ExecutionBundleBuilder()
        self.cuda_resolver = cuda_resolver or CudaCompatibilityResolver()
        self.runtime_resolver = runtime_resolver or PythonRuntimeResolver()
        self.native_planner = native_planner or NativeEnvironmentPlanner(
            runtime_resolver=self.runtime_resolver
        )

    def submit(
        self,
        config_path: str | Path,
        *,
        cluster: str,
        resources: ResourceRequest | None = None,
        dry_run: bool = False,
        run_arguments: Sequence[str] = (),
        group_id: str | None = None,
        reserved_job_id: str | None = None,
        allow_duplicate: bool = False,
        progress: Callable[[str], None] | None = None,
        entrypoint_builder: Callable[[PreparedWork], Sequence[str]] | None = None,
        input_bindings: Mapping[str, Any] | None = None,
        result_dependency_pins: Mapping[str, Any] | None = None,
        execution_root: str | Path | None = None,
    ) -> tuple[JobHandle, ExecutionBundle]:
        """Build/cache a bundle, stage it and submit the normal remote run command."""
        from lambdaforge.controlplane.ResultDependencyPlanner import ResultDependencyPlanner

        frozen = result_dependency_pins
        if frozen is None and reserved_job_id is not None:
            try:
                frozen = self.jobs.store.get(reserved_job_id).metadata.get("result_dependency_pins")
            except (FileNotFoundError, KeyError):
                pass
        planner = ResultDependencyPlanner(self.jobs, cluster, frozen=frozen)
        with ExitStack() as preparation, planner.activate():
            return self._submit(
                config_path,
                cluster=cluster,
                resources=resources,
                dry_run=dry_run,
                run_arguments=run_arguments,
                group_id=group_id,
                reserved_job_id=reserved_job_id,
                allow_duplicate=allow_duplicate,
                progress=progress,
                entrypoint_builder=entrypoint_builder,
                input_bindings=input_bindings,
                preparation=preparation,
                result_planner=planner,
                execution_root=execution_root,
            )

    def _submit(
        self,
        config_path: str | Path,
        *,
        cluster: str,
        resources: ResourceRequest | None,
        dry_run: bool,
        run_arguments: Sequence[str],
        group_id: str | None,
        reserved_job_id: str | None,
        allow_duplicate: bool,
        progress: Callable[[str], None] | None,
        entrypoint_builder: Callable[[PreparedWork], Sequence[str]] | None,
        input_bindings: Mapping[str, Any] | None,
        preparation: ExitStack,
        result_planner: ResultDependencyPlanner,
        execution_root: str | Path | None = None,
    ) -> tuple[JobHandle, ExecutionBundle]:
        """Native preparation with exact GC references retained until provider hand-off."""
        notify = progress or (lambda _phase: None)
        dependency_resolution_id: str | None = None
        library_policy: NativeLibraryPolicy | None = None
        library_evidence: dict[str, Any] | None = None
        if entrypoint_builder is not None:
            if run_arguments:
                raise ValueError("Prepared entrypoints cannot silently ignore run arguments.")
            reserved_job_id = reserved_job_id or self.jobs.new_id()
        if self.catalog.project is not None and not self.catalog.project.owns_source(
            str(Path(config_path).resolve())
        ):
            raise ValueError(
                "The YAML belongs to another project. Run lf from that project's directory."
            )
        notify("validation")
        profile = self.catalog.get(cluster)
        assert profile.storage is not None
        storage = profile.storage
        dataset_lookup = None
        if cluster != "local":
            from lambdaforge.data.DatasetService import DatasetService

            dataset_lookup = DatasetService.work_input_lookup(
                config_path, cluster=cluster, clusters=self.catalog, factory=self.factory
            )
        descriptor = ConfigurationDescriptor.from_path(
            config_path, input_bindings=input_bindings, dataset_lookup=dataset_lookup
        )
        if result_planner.frozen is not None and set(result_planner.snapshot) != set(
            result_planner.frozen
        ):
            raise ValueError("Historical dependency declarations changed after planning.")
        if not dry_run:
            result_planner.require_placement()
        locations = {
            row["evidence_id"]: row["directory"] for row in result_planner.report
            if row["placement"] == "reuse"
        }
        dataset_ids = descriptor.dataset_input_ids
        request = resources or ConfigurationResourceResolver.resolve(
            config_path,
            dataset_lookup=dataset_ids.__getitem__ if dataset_ids else None,
        )
        if reserved_job_id is not None and not dry_run:
            try:
                reservation = self.jobs.get(reserved_job_id, refresh=False)
            except (KeyError, FileNotFoundError):
                pass
            else:
                pinned_datasets = reservation.metadata.get("dataset_input_ids")
                if pinned_datasets is not None and pinned_datasets != dataset_ids:
                    raise ValueError("Dataset content changed since submission was enqueued.")
        project = self._project_root(Path(config_path).resolve().parent)
        gpu_mode = profile.gpu_access.effective_mode(profile.scheduler)
        if request.gpu_count > 0 and gpu_mode == "command":
            profile.gpu_access.require_owned_reservation_contract()
        if not dry_run and not allow_duplicate:
            execution_target = cluster
            if reserved_job_id is not None:
                try:
                    reserved = self.jobs.get(reserved_job_id, refresh=False)
                except (KeyError, FileNotFoundError):
                    pass  # Internal prepared callers may reserve only their provider identity.
                else:
                    pinned = reserved.metadata.get("pinned_scientific_identity")
                    if pinned is not None and pinned != descriptor.scientific_identity:
                        raise ValueError(
                            "Pinned submission configuration/code/inputs changed after review."
                        )
                    if (
                        input_bindings
                        and reserved.metadata.get("scientific_identity")
                        != descriptor.scientific_identity
                    ):
                        raise ValueError(
                            "Selected input/configuration changed since submission preview."
                        )
                    execution_target = str(reserved.metadata.get("execution_target", cluster))
            self.jobs.refuse_active_execution(
                descriptor.scientific_identity,
                execution_target,
                name=descriptor.name,
                source=descriptor.source,
                exclude_job_id=reserved_job_id,
            )
        transport = self.factory.transport(profile) if cluster != "local" else None
        target_capacity: dict[str, Any] = {"reliable": False, "allocatable_gpus": None}
        if request.gpu_count:
            target_capacity = check_target_capacity(
                profile, transport or self.factory.transport(profile), request.gpu_count
            )
        runtime: PythonRuntime | None = None
        effective_profile = profile
        torch_plan = None
        native_plan: NativeEnvironmentPlan | None = None
        environment_cleanup: Mapping[str, Any] | None = None
        native_specification = NativeEnvironmentSpecification.discover(project)
        if transport is not None and profile.environment == "managed":
            notify("runtime")
            requirement = PythonRuntimeRequirements.project(project)
            requirements = tuple(
                value
                for value in (
                    requirement,
                    (
                        native_specification.python_requirement
                        if native_specification is not None
                        else None
                    ),
                )
                if value
            )
            rejected: list[str] = []
            while True:
                try:
                    runtime = self.runtime_resolver.resolve(
                        profile,
                        transport,
                        requirements=requirements,
                        excluded_runtime_ids=rejected,
                        dry_run=dry_run,
                    )
                except NoCompatiblePythonRuntimeError as error:
                    if rejected:
                        raise NoCompatibleTorchWheelError(
                            "No Python runtime satisfies the combined LambdaForge, consumer "
                            "project and official PyTorch wheel constraints. Candidate runtimes "
                            f"rejected by PyTorch: {tuple(rejected)}."
                        ) from error
                    raise
                if not runtime.ready:
                    raise RuntimeError(
                        "This read-only run plan requires a managed Python runtime that is not "
                        f"provisioned yet ({runtime.version}). Inspect with 'lf clusters bootstrap "
                        f"{cluster} --dry-run', then bootstrap the cluster before planning work."
                    )
                if native_specification is not None:
                    if dry_run:
                        native_plan = self.native_planner.cached_plan(
                            native_specification,
                            runtime,
                        )
                        if native_plan is None:
                            raise RuntimeError(
                                "This run plan requires a prepared exact native package solve. "
                                f"Run 'lf clusters bootstrap {cluster} --project "
                                f"{project} --dry-run', then bootstrap without --dry-run."
                            )
                    else:
                        native_plan = self.native_planner.plan(
                            native_specification,
                            profile,
                            transport,
                            runtime,
                        )
                target_version = native_plan.python_version if native_plan is not None else None
                if not target_requires_pytorch(
                    project,
                    profile,
                    transport,
                    runtime=runtime,
                    target_python_version=target_version,
                ):
                    break
                if request.gpu_count and (
                    profile.pytorch.channel == "cpu" or profile.pytorch.require_cuda is False
                ):
                    raise ValueError(
                        f"Work resources request {request.gpu_count} GPU(s), but cluster "
                        f"{cluster!r} explicitly permits only a CPU PyTorch environment. Set "
                        "pytorch.channel=auto (or a compatible CUDA channel) and "
                        "pytorch.require_cuda=true."
                    )
                # Only a target with an active PyTorch requirement needs a backend policy.
                resolution_profile = replace(
                    profile,
                    pytorch=TorchInstallationPolicy(
                        profile.pytorch.channel, bool(request.gpu_count)
                    ),
                )
                try:
                    torch_plan = self.cuda_resolver.resolve(
                        resolution_profile,
                        transport,
                        python_executable=runtime.executable,
                        **(
                            {"target_python_version": target_version}
                            if target_version not in {None, runtime.version}
                            else {}
                        ),
                    )
                    break
                except NoCompatibleTorchWheelError:
                    rejected.append(runtime.runtime_id)
                    if profile.runtime_policy.strategy == "existing":
                        raise
            effective_profile = replace(
                profile,
                python=runtime.executable,
                python_runtime=PythonRuntimePolicy("existing", runtime.executable),
            )
        notify("bundle")
        bundle = self.bundles.build(
            config_path,
            effective_profile,
            input_bindings=input_bindings,
            dataset_input_ids=dataset_ids or None,
            result_plan=result_planner.report,
            dependency_policy=(
                {
                    "python_runtime": runtime.to_dict(),
                    **({"pytorch": torch_plan.to_dict()} if torch_plan is not None else {}),
                    **(
                        {"native_environment": native_plan.to_dict()}
                        if native_plan is not None
                        else {}
                    ),
                }
                if runtime is not None
                else None
            ),
        )
        missing_results = tuple(
            row for row in bundle.result_inputs if row["evidence_id"] not in locations
        )
        if missing_results and not dry_run:
            if transport is None:
                result_planner.require_placement()
            else:
                # Preserve manually materialized exact placements from earlier releases.
                self._verify_result_inputs(transport, effective_profile, missing_results)
        if transport is not None and bundle.shared_inputs:
            notify("inputs")
            self._verify_shared_inputs(transport, effective_profile, bundle.shared_inputs)
        if transport is not None and bundle.product_inputs:
            notify("inputs")
            self._verify_product_inputs(transport, effective_profile, bundle.product_inputs)
        placed_artifacts: tuple[Any, ...] = ()
        if not dry_run and project is not None:
            from lambdaforge.work.config import WorkConfig

            cfg_for_artifacts = WorkConfig.from_yaml(config_path)
            referenced_artifacts: list[str] = []

            def _scan_artifacts(obj: Any) -> None:
                if isinstance(obj, Mapping):
                    if set(obj) == {"artifact"}:
                        aid = str(obj["artifact"]).strip()
                        if aid and aid not in referenced_artifacts:
                            referenced_artifacts.append(aid)
                    else:
                        for v in obj.values():
                            _scan_artifacts(v)
                elif isinstance(obj, list):
                    for item in obj:
                        _scan_artifacts(item)

            for lvl in cfg_for_artifacts.levels:
                for run_def in lvl.runs:
                    _scan_artifacts(run_def.parameters)

            if referenced_artifacts:
                from lambdaforge.artifacts.placement import DataPlacementService
                from lambdaforge.artifacts.service import ArtifactService
                from lambdaforge.artifacts.transfers import TransferService

                notify("inputs")
                art_svc = ArtifactService(project / ".lambdaforge" / "artifacts")
                tr_svc = TransferService.from_cluster_catalog(
                    art_svc, self.catalog, factory=self.factory
                )
                target_root: str | Path = (
                    (project / ".lambdaforge" / "materialized-artifacts")
                    if cluster == "local"
                    else str(PurePosixPath(storage.cache_root) / "artifacts")
                )
                placed_artifacts = DataPlacementService(art_svc, tr_svc).ensure_placed(
                    referenced_artifacts,
                    target_endpoint=cluster,
                    target_root=target_root,
                )
        work_dir: str | Path
        if cluster == "local":
            work_dir = Path(config_path).resolve().parent
            pinned_arguments = tuple(run_arguments)
            local_prefix = profile.command_prefix
            env_overrides: list[str] = []
            if placed_artifacts and project is not None:
                reserved_job_id = reserved_job_id or JobService.new_id()
                job_bindings_dir = project / ".lambdaforge" / "jobs" / reserved_job_id
                job_bindings_dir.mkdir(parents=True, exist_ok=True)
                local_bindings_path = job_bindings_dir / "artifact-bindings.json"
                local_bindings_path.write_text(
                    json.dumps(
                        {item.artifact_id: item.to_dict() for item in placed_artifacts},
                        indent=2,
                        sort_keys=True,
                    ),
                    encoding="utf-8",
                )
                env_overrides.append(
                    f"LAMBDAFORGE_ARTIFACT_BINDINGS_PATH={local_bindings_path}"
                )
            if execution_root is not None:
                env_overrides.append(f"LAMBDAFORGE_RUN_ROOT={Path(execution_root).resolve()}")
            if project is not None:
                existing_pp = os.environ.get("PYTHONPATH", "")
                pp_entries = [str(project)]
                if existing_pp:
                    pp_entries.append(existing_pp)
                env_overrides.append(f"PYTHONPATH={os.pathsep.join(pp_entries)}")
            if bundle.product_inputs or bundle.result_inputs:
                pinned_arguments = (
                    *pinned_arguments,
                    "--input-pins",
                    str(bundle.directory / "input-pins.json"),
                )
            if bundle.result_inputs:
                result_project = project or Path(config_path).resolve().parent
                env_overrides.append(
                    f"LAMBDAFORGE_RESULT_INPUT_ROOT={result_project / '.lambdaforge/runs'}"
                )
            if env_overrides and os.name == "posix":
                local_prefix = (*local_prefix, "env", *env_overrides)
            command = self._command(
                local_prefix,
                profile.python,
                str(Path(config_path).resolve()),
                pinned_arguments,
            )
            config = str(Path(config_path).resolve())
            execution_prefix = profile.command_prefix
            executable = profile.python
        else:
            notify("staging")
            storage = profile.storage
            assert storage is not None
            remote_dir = str(PurePosixPath(storage.bundle_root) / bundle.bundle_id)
            assert transport is not None
            if not dry_run:
                reserved_job_id = reserved_job_id or JobService.new_id()
                preparation.enter_context(
                    CacheBuildLease.preparation(
                        transport,
                        cache_root=PurePosixPath(storage.cache_root),
                        environment=bundle.environment_id,
                        bundle_id=bundle.bundle_id,
                        job_id=reserved_job_id,
                        work_dir=str(PurePosixPath(storage.job_root) / reserved_job_id / "work"),
                        python=effective_profile.python,
                        runtime_id=runtime.runtime_id if runtime is not None else None,
                    )
                )
                created = transport.run(("mkdir", "-p", str(PurePosixPath(remote_dir).parent)))
                if created.returncode:
                    raise RuntimeError(f"Could not create remote bundle cache: {created.stderr}")
                cached = transport.run(
                    ("test", "-f", str(PurePosixPath(remote_dir) / "manifest.json"))
                )
                if cached.returncode != 0:
                    transport.put(bundle.directory, remote_dir)
            if dry_run:
                remote_python = (
                    str(
                        PurePosixPath(storage.environment_root)
                        / str(bundle.environment_id)
                        / "bin"
                        / "python"
                    )
                    if profile.environment == "managed"
                    else profile.python
                )
            else:
                notify("environment")
                prepared = self.factory.environment_provider(effective_profile).prepare(
                    effective_profile,
                    transport,
                    bundle,
                    remote_bundle_dir=remote_dir,
                )
                if (
                    entrypoint_builder is not None
                    and bundle.environment_id is not None
                    and prepared.environment_id != bundle.environment_id
                ):
                    raise ValueError(
                        "Prepared interpreter belongs to another environment identity."
                    )
                remote_python = prepared.python
                library_policy = prepared.library_policy
                library_evidence = prepared.library_evidence
                dependency_resolution_id = prepared.dependency_resolution_id
                if runtime is not None:
                    self.runtime_resolver.activate(profile, transport, runtime)
                if prepared.environment_id not in {None, "existing"}:
                    notify("cleanup")
                    try:
                        environment_cleanup = StorageService(
                            self.catalog, self.factory, jobs=self.jobs
                        ).prune_environments(
                            cluster,
                            keep=(str(prepared.environment_id),),
                            apply=True,
                        )
                    except Exception as error:
                        # A collector problem must not invalidate a verified environment or
                        # prevent scientific work. Preserve it for operator diagnosis instead.
                        environment_cleanup = {"warning": f"{type(error).__name__}: {error}"}
            work_dir = remote_dir
            config = str(PurePosixPath(remote_dir) / "config.yaml")
            if not dry_run:
                reserved_job_id = reserved_job_id or JobService.new_id()
                work_dir = str(PurePosixPath(storage.job_root) / reserved_job_id / "work")
                staged = transport.run(("mkdir", "-p", str(work_dir)))
                if staged.returncode:
                    raise RuntimeError(f"Could not create job workspace: {staged.stderr}")
                # Copy-on-write is safe for mutable job workspaces and avoids physically
                # copying an unchanged cached bundle on filesystems that support reflinks.
                # Portable clusters fall back to the established recursive copy.
                copied = transport.run(
                    ("cp", "-a", "--reflink=auto", f"{remote_dir}/.", str(work_dir))
                )
                if copied.returncode:
                    copied = transport.run(("cp", "-a", f"{remote_dir}/.", str(work_dir)))
                if copied.returncode:
                    raise RuntimeError(f"Could not stage job workspace: {copied.stderr}")
                config = str(PurePosixPath(str(work_dir)) / "config.yaml")
            environment_assignments: list[str] = []
            trust = runtime.tls_trust if runtime is not None else None
            if isinstance(trust, TlsTrust):
                environment_assignments.extend(trust.assignments())
            if profile.environment == "managed":
                inherited_path = transport.run((*profile.command_prefix, "printenv", "PATH"))
                fallback_path = "/usr/local/bin:/usr/bin:/bin"
                path_value = inherited_path.stdout.strip().splitlines()
                selected_path = (
                    path_value[0]
                    if inherited_path.returncode == 0 and path_value
                    else fallback_path
                )
                environment_assignments.append(
                    f"PATH={PurePosixPath(remote_python).parent}:{selected_path}"
                )
            environment_assignments.extend(
                (
                    "LAMBDAFORGE_DATASET_REGISTRY="
                    f"{PurePosixPath(storage.state_root) / 'datasets.json'}",
                    f"LAMBDAFORGE_CACHE_ROOT={storage.cache_root}",
                    f"LAMBDAFORGE_PRODUCT_ROOT={storage.product_root}",
                    "LAMBDAFORGE_RESULT_INPUT_ROOT="
                    f"{PurePosixPath(storage.state_root) / 'results'}",
                    "LAMBDAFORGE_STORAGE_POLICY=" + json.dumps(storage.to_dict()),
                    f"LAMBDAFORGE_CLUSTER={cluster}",
                    f"LAMBDAFORGE_GPU_ACCESS_MODE={gpu_mode}",
                    "LAMBDAFORGE_RESOURCE_SAFETY=" + json.dumps(profile.resource_safety.to_dict()),
                    f"LAMBDAFORGE_REQUESTED_GPUS={request.gpu_count}",
                    "LAMBDAFORGE_BUNDLE=1",
                    "LAMBDAFORGE_EXECUTION_MODE=worker",
                    f"LAMBDAFORGE_JOB_ID={reserved_job_id}" if reserved_job_id else "",
                    (
                        "LAMBDAFORGE_PROGRESS_PATH="
                        f"{PurePosixPath(str(work_dir)).parent / 'progress.json'}"
                        if reserved_job_id
                        else ""
                    ),
                    (
                        "LAMBDAFORGE_JOB_RESULT_PATH="
                        f"{PurePosixPath(str(work_dir)).parent / 'result.json'}"
                        if reserved_job_id
                        else ""
                    ),
                    (
                        f"LAMBDAFORGE_STUDY_PATH={PurePosixPath(str(work_dir)).parent / 'study'}"
                        if reserved_job_id
                        else ""
                    ),
                )
            )
            environment_assignments = [value for value in environment_assignments if value]
            if storage.dataset_root is not None:
                environment_assignments.append(f"LAMBDAFORGE_DATASET_ROOT={storage.dataset_root}")
            environment_prefix = (
                ("env", *environment_assignments) if environment_assignments else ()
            )
            if dry_run and native_plan is not None:
                layer = (bundle.environment_policy or {}).get("dependency_layer")
                dependency = (
                    str(layer["identity"])
                    if isinstance(layer, Mapping)
                    else str(bundle.environment_id)
                )
                library_policy = NativeLibraryPolicy(
                    str(PurePosixPath(storage.environment_root) / dependency)
                )
            environment_prefix = (
                *environment_prefix,
                *(library_policy.launch_prefix(profile.python) if library_policy else ()),
            )
            command = self._command(
                (*profile.command_prefix, *environment_prefix),
                remote_python,
                config,
                run_arguments,
            )
            execution_prefix = (*profile.command_prefix, *environment_prefix)
            executable = remote_python
        if entrypoint_builder is not None:
            assert reserved_job_id is not None
            transport = transport or self.factory.transport(profile)
            module_argv = tuple(
                entrypoint_builder(
                    PreparedWork(
                        profile,
                        transport,
                        bundle,
                        executable,
                        config,
                        str(work_dir),
                        reserved_job_id,
                        dry_run,
                    )
                )
            )
            if (
                not module_argv
                or any(not isinstance(value, str) or not value for value in module_argv)
                or re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", module_argv[0]) is None
            ):
                raise ValueError("Prepared entrypoints require a nonempty module argv.")
            command = (*execution_prefix, executable, "-m", *module_argv)
        if not dry_run and "--resume-execution" in run_arguments:
            self._verify_recovery_binding_runtime(
                transport or self.factory.transport(profile),
                executable,
                library_policy=library_policy,
                operational_changes="--accept-operational-changes" in run_arguments,
            )
        from lambdaforge.controlplane.ToolRuntimeService import ToolRuntimeService
        from lambdaforge.controlplane.ToolRuntimeSpecification import ToolRuntimeSpecification

        tool_specs = ToolRuntimeSpecification.discover(project)
        tool_bindings: tuple[dict[str, Any], ...] = ()
        if tool_specs and not dry_run:
            expected = json.loads(bundle.manifest_path.read_text()).get("tool_runtime_declarations")
            if expected != [spec.descriptor() for spec in tool_specs]:
                raise ValueError(
                    "Tool declarations/code changed after bundle validation; retry preparation."
                )
            notify("tool-runtimes")
            transport = transport or self.factory.transport(profile)
            tool_service = ToolRuntimeService(self.runtime_resolver)
            tool_bindings = tool_service.prepare(tool_specs, profile, transport, retain=preparation)
            if expected != [spec.descriptor() for spec in tool_specs]:
                raise ValueError(
                    "Tool source changed during preparation; "
                    "no scientific computation was launched."
                )
            reserved_job_id = reserved_job_id or JobService.new_id()
            binding_path = tool_service.bind_job(profile, transport, reserved_job_id, tool_bindings)
            command = ("env", f"LAMBDAFORGE_TOOL_RUNTIMES_PATH={binding_path}", *command)
        if placed_artifacts and not dry_run and cluster != "local":
            assert transport is not None and profile.storage is not None
            reserved_job_id = reserved_job_id or JobService.new_id()
            remote_job_dir = PurePosixPath(profile.storage.job_root) / reserved_job_id
            remote_bindings_path = str(remote_job_dir / "artifact-bindings.json")
            bindings_payload = json.dumps(
                {item.artifact_id: item.to_dict() for item in placed_artifacts},
                indent=2,
                sort_keys=True,
            )
            written = transport.run(
                (
                    executable,
                    "-c",
                    "import os, sys; from pathlib import Path; "
                    "p = Path(sys.argv[1]); p.parent.mkdir(parents=True, exist_ok=True); "
                    "tmp = p.with_suffix('.tmp'); tmp.write_text(sys.argv[2], encoding='utf-8'); "
                    "os.replace(tmp, p)",
                    remote_bindings_path,
                    bindings_payload,
                )
            )
            if written.returncode:
                raise RuntimeError(
                    f"Could not stage Job artifact bindings on {cluster!r}: "
                    f"{written.stderr.strip()}"
                )
            command = (
                "env",
                f"LAMBDAFORGE_ARTIFACT_BINDINGS_PATH={remote_bindings_path}",
                *command,
            )
        if dataset_ids:
            from lambdaforge.work.dataset_inputs import SNAPSHOT_VARIABLE

            command = ("env", f"{SNAPSHOT_VARIABLE}={json.dumps(dict(dataset_ids))}", *command)
        if locations:
            from lambdaforge.work.ResultInput import RESULT_LOCATIONS

            command = ("env", f"{RESULT_LOCATIONS}={json.dumps(locations)}", *command)
        if request.gpu_count > 0 and gpu_mode == "command":
            command = profile.gpu_access.wrap(command)
        environment_id = bundle.environment_id or "existing"
        if reserved_job_id is not None:
            try:
                reservation = self.jobs.get(reserved_job_id, refresh=False)
            except (KeyError, FileNotFoundError):
                pass  # Existing internal prepared callers may reserve only at provider submit.
            else:
                retained = (
                    reservation.metadata.get("study_extension", {}).get("retained_runtime") or {}
                )
                if retained:
                    if entrypoint_builder is None or executable != retained.get("python"):
                        raise ValueError("Retained extension runtime was not prepared/verified.")
                    environment_id = str(retained["environment_id"])
        notify("scheduler")
        try:
            handle = self.jobs.submit(
                command,
                cluster=cluster,
                resources=request,
                work_dir=work_dir,
                dry_run=dry_run,
                bundle_id=bundle.bundle_id,
                config_path=config,
                metadata={
                    "bundle_size_bytes": bundle.size_bytes,
                    "environment_id": environment_id,
                    "dependency_resolution_id": dependency_resolution_id,
                    "native_library_policy": library_policy.to_dict() if library_policy else None,
                    "native_libraries": library_evidence,
                    **({"tool_runtimes": tool_bindings} if tool_bindings else {}),
                    **descriptor.metadata(),
                    **(
                        {"result_dependency_pins": result_planner.snapshot}
                        if result_planner.report else {}
                    ),
                    "execution_identity": f"{cluster}:{bundle.bundle_id}",
                    "remote_config_path": config,
                    "pytorch": torch_plan.to_dict() if torch_plan is not None else None,
                    "python_runtime_id": runtime.runtime_id if runtime is not None else None,
                    "native_environment": (
                        native_plan.to_dict() if native_plan is not None else None
                    ),
                    "environment_cleanup": environment_cleanup,
                    "target_capacity": target_capacity,
                    "resources": request.to_dict(),
                    "rerun": "--rerun" in run_arguments,
                    **(
                        {"execution_root": str(Path(execution_root).resolve())}
                        if execution_root is not None
                        else {}
                    ),
                    **({"project_root": str(project)} if project is not None else {}),
                    **(
                        {"project_id": self.catalog.project.project_id}
                        if self.catalog.project is not None
                        else {}
                    ),
                },
                job_id=reserved_job_id,
                group_id=group_id,
                job_type=descriptor.job_type,
            )
        except Exception:
            raise
        return handle, bundle

    @staticmethod
    def _verify_shared_inputs(
        transport: Transport,
        profile: ClusterProfile,
        inputs: Sequence[Mapping[str, Any]],
    ) -> None:
        """Require an exact remote counterpart for every non-transferred project input."""
        probe = r"""
import hashlib
import json
import sys
import unicodedata
from pathlib import Path
from stat import S_ISDIR, S_ISREG

path = Path(sys.argv[1])
algorithm = sys.argv[2]
try:
    if path.is_symlink() or (not path.is_file() and not path.is_dir()):
        raise ValueError("path is missing, symbolic, or not a regular file/directory")
    records = []
    if path.is_file():
        raw = path.name
        records = [("file", "", raw, path, (), (raw.encode("utf-8", errors="strict"),))]
    else:
        identities = {}
        for item in path.rglob("*"):
            if item.is_symlink():
                raise ValueError(f"content contains symbolic link: {item}")
            mode = item.stat(follow_symlinks=False).st_mode
            if S_ISDIR(mode):
                kind = "directory"
            elif S_ISREG(mode):
                kind = "file"
            else:
                raise ValueError(f"content contains special filesystem entry: {item}")
            relative_path = item.relative_to(path)
            normalized = tuple(unicodedata.normalize("NFC", part) for part in relative_path.parts)
            encoded_key = tuple(part.encode("utf-8", errors="strict") for part in normalized)
            relative = "/".join(normalized)
            raw_relative = relative_path.as_posix()
            raw_key = tuple(
                part.encode("utf-8", errors="strict") for part in relative_path.parts
            )
            if relative in identities and identities[relative] != item:
                raise ValueError("content contains canonically colliding Unicode paths")
            identities[relative] = item
            records.append((kind, relative, raw_relative, item, encoded_key, raw_key))
        records.sort(key=lambda record: record[4] if algorithm.endswith("v2") else record[5])

    if algorithm == "lambdaforge-content-v2":
        digest = hashlib.sha256(b"LambdaForge content identity\0v2\0")
        digest.update(b"F" if path.is_file() else b"D")
    elif algorithm == "lambdaforge-content-v1":
        digest = hashlib.sha256()
    else:
        raise ValueError(f"unsupported fingerprint algorithm: {algorithm}")
    size = 0
    for kind, relative, raw_relative, item, _key, _raw_key in records:
        if algorithm == "lambdaforge-content-v1" and kind == "directory":
            continue
        if algorithm == "lambdaforge-content-v1":
            legacy_relative = raw_relative
            digest.update(legacy_relative.encode("utf-8"))
            digest.update(b"\0")
        else:
            encoded = relative.encode("utf-8", errors="strict")
            digest.update(b"F" if kind == "file" else b"D")
            digest.update(len(encoded).to_bytes(8, byteorder="big", signed=False))
            digest.update(encoded)
            if kind == "directory":
                continue
        before = item.stat(follow_symlinks=False)
        if algorithm == "lambdaforge-content-v2":
            digest.update(before.st_size.to_bytes(8, byteorder="big", signed=False))
        with item.open("rb") as handle:
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
                size += len(chunk)
        after = item.stat(follow_symlinks=False)
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"content changed while it was being fingerprinted: {item}")
    print(json.dumps({
        "kind": "file" if path.is_file() else "directory",
        "sha256": digest.hexdigest(),
        "size_bytes": size,
    }, sort_keys=True))
except Exception as error:
    print(f"{type(error).__name__}: {error}", file=sys.stderr)
    raise SystemExit(2)
"""
        for expected in inputs:
            remote_path = str(expected["remote_path"])
            algorithm = str(expected.get("fingerprint_algorithm", LEGACY_FINGERPRINT_ALGORITHM))
            if algorithm not in {
                LEGACY_FINGERPRINT_ALGORITHM,
                CANONICAL_FINGERPRINT_ALGORITHM,
            }:
                raise ValueError(
                    f"Shared project input {expected['configured']!r} uses unsupported "
                    f"fingerprint algorithm {algorithm!r}. Rebuild its execution bundle."
                )
            result = transport.run(
                (*profile.command_prefix, profile.python, "-c", probe, remote_path, algorithm),
                timeout=None,
            )
            if result.returncode:
                reason = (
                    result.stderr.strip().splitlines()[-1]
                    if result.stderr.strip()
                    else "probe failed"
                )
                raise ValueError(
                    f"Shared project input {expected['configured']!r} is not usable at "
                    f"{remote_path}: {reason}. Synchronize that project-relative path to the "
                    "cluster project_root, or use a managed dataset."
                )
            try:
                observed = json.loads(result.stdout)
            except (TypeError, json.JSONDecodeError) as error:
                raise RuntimeError(
                    f"Could not read the remote identity of shared input {remote_path}."
                ) from error
            differences = [
                f"{field} expected={expected[field]!r} observed={observed.get(field)!r}"
                for field in ("kind", "sha256", "size_bytes")
                if observed.get(field) != expected[field]
            ]
            if differences:
                raise ValueError(
                    f"Shared project input {expected['configured']!r} differs at {remote_path}: "
                    f"{'; '.join(differences)}. Synchronize the remote mirror before retrying; "
                    "LambdaForge will not run against stale or partial input data."
                )

    @staticmethod
    def _verify_result_inputs(
        transport: Transport,
        profile: ClusterProfile,
        inputs: Sequence[Mapping[str, Any]],
    ) -> None:
        """Preview availability of frozen evidence on the destination without downloading assets."""
        assert profile.storage is not None
        script = """
import json, os, pathlib, sys
from lambdaforge.work.ResultInput import resolve_result_input
os.environ['LAMBDAFORGE_RESULT_INPUT_ROOT'] = sys.argv[1]
value, _ = resolve_result_input(json.loads(sys.argv[2]), pathlib.Path.cwd())
print(json.dumps(value.requirement.to_dict()))
"""
        prefix = ControlPlaneFactory.reader_command(profile, preferred=profile.python)
        for expected in inputs:
            response = transport.run(
                (
                    *prefix,
                    "-c",
                    script,
                    str(PurePosixPath(profile.storage.state_root) / "results"),
                    json.dumps(dict(expected)),
                ),
                timeout=30,
            )
            if response.returncode:
                raise ValueError(
                    f"Historical Execution {expected['execution']} "
                    f"is not materialized on {profile.name}: "
                    f"{response.stderr[-500:]}. Export/import the verified package into "
                    f"{PurePosixPath(profile.storage.state_root) / 'results'}; "
                    "dependency bytes are never transferred by preview."
                )
            if len(response.stdout.encode()) > 8192 or json.loads(response.stdout) != dict(
                expected
            ):
                raise ValueError("Remote historical evidence differs from its pinned identity.")

    @staticmethod
    def _verify_product_inputs(
        transport: Transport,
        profile: ClusterProfile,
        inputs: Sequence[Mapping[str, Any]],
    ) -> None:
        """Check bounded imported metadata/placement on its host, never download model bytes."""
        from lambdaforge.products.models import StudyProduct
        from lambdaforge.products.registry import _encoded

        assert profile.storage is not None
        probe = """
import json, pathlib, re, sys
try:
    root = pathlib.Path(sys.argv[1])
    content = sys.argv[2]
    if (not root.is_absolute() or root.resolve() != root
            or not re.fullmatch(r'sha256:[0-9a-f]{64}', content)):
        raise ValueError('unsafe product root/identity')
    owned = root / 'objects' / content[7:]
    manifest = owned / 'manifest.json'
    if (manifest.resolve() != manifest or not manifest.is_file()
            or manifest.stat().st_size > 512 * 1024):
        raise ValueError('missing/unsafe/bounded product manifest')
    text = manifest.read_text(encoding='utf-8')
    value = json.loads(text)
    for artifact in value.get('artifacts', []):
        relative = artifact['path']
        if (not isinstance(relative, str) or '\\\\' in relative or ':' in relative
                or any(part in ('', '.', '..') for part in relative.split('/'))):
            raise ValueError('unsafe product artifact path')
        path = owned / relative
        if (not path.is_relative_to(owned) or path.resolve() != path or not path.is_file()
                or path.stat().st_size != artifact['size_bytes']):
            raise ValueError('missing/unsafe product artifact placement')
    print(text)
except Exception as error:
    print(f'{type(error).__name__}: {error}', file=sys.stderr)
    raise SystemExit(2)
"""
        for expected in inputs:
            result = transport.run(
                (
                    *profile.command_prefix,
                    profile.python,
                    "-c",
                    probe,
                    profile.storage.product_root,
                    str(expected["name"]),
                ),
                timeout=30,
            )
            if result.returncode:
                raise ValueError(
                    f"Product {expected['name']} is not materialized on {profile.name}: "
                    f"{result.stderr.strip()[-300:]}. Export/import the exact product into "
                    f"{profile.storage.product_root}; model bytes are never copied implicitly."
                )
            if len(result.stdout.encode("utf-8")) > 512 * 1024 + 1:
                raise ValueError("Remote product metadata exceeds its bounded contract.")
            product = StudyProduct.from_dict(json.loads(result.stdout))
            if (
                expected.get("artifact") is not None
                and len([item for item in product.artifacts if item.name == expected["artifact"]])
                != 1
            ):
                raise ValueError("Remote product does not contain the exact selected artifact.")
            if (
                product.content_id != expected["name"]
                or product.contract.identifier != expected["contract"]
            ):
                raise ValueError(
                    "Remote product content/contract differs from the frozen dependency."
                )
            for key, value in expected.get("expect", {}).items():
                if key not in product.scientific_meaning or _encoded(value) != _encoded(
                    product.scientific_meaning[key]
                ):
                    raise ValueError(f"Remote product scientific expectation differs for {key!r}.")

    @staticmethod
    def _verify_recovery_binding_runtime(
        transport: Transport,
        python: str,
        *,
        library_policy: NativeLibraryPolicy | None = None,
        operational_changes: bool = False,
    ) -> None:
        """A new preview helper must never attest an obsolete recovery worker implementation."""
        from lambdaforge.work.RecoveryAllocationGuard import OPERATIONAL_RECOVERY_CONTRACT
        from lambdaforge.work.staged_input_identity import RECOVERY_BINDING_CONTRACT

        extra = (
            "from lambdaforge.work.RecoveryAllocationGuard import OPERATIONAL_RECOVERY_CONTRACT; "
            "print(OPERATIONAL_RECOVERY_CONTRACT); "
            "from lambdaforge.work.RecoveryConcurrency import CONCURRENCY_RECOVERY_CONTRACT; "
            "print(CONCURRENCY_RECOVERY_CONTRACT); "
            if operational_changes
            else ""
        )

        result = transport.run(
            (
                *(library_policy.launch_prefix(python) if library_policy else ()),
                python,
                "-c",
                extra
                + "from lambdaforge.work.staged_input_identity import RECOVERY_BINDING_CONTRACT; "
                "print(RECOVERY_BINDING_CONTRACT)",
            ),
            timeout=20,
        )
        from lambdaforge.work.RecoveryConcurrency import CONCURRENCY_RECOVERY_CONTRACT

        expected = (
            (OPERATIONAL_RECOVERY_CONTRACT + "\n" + CONCURRENCY_RECOVERY_CONTRACT + "\n")
            if operational_changes
            else ""
        )
        expected += RECOVERY_BINDING_CONTRACT
        if result.returncode or result.stdout.strip() != expected:
            raise ValueError(
                "Recovery worker runtime lacks the required recovery contracts "
                f"({expected.replace(chr(10), ', ')}); inspection is read-only "
                "and may use a newer controller helper. Prepare/bootstrap an updated managed LF "
                "runtime before retry; do not patch historical environments "
                "or change scientific YAML. "
                "No scientific recovery Job was launched."
            )

    @staticmethod
    def _project_root(start: Path) -> Path | None:
        return next(
            (
                candidate
                for candidate in (start, *start.parents)
                if (candidate / "pyproject.toml").is_file()
            ),
            None,
        )

    @staticmethod
    def _scientific_identity(config_path: str | Path) -> str:
        return ConfigurationDescriptor.from_path(config_path).scientific_identity

    @staticmethod
    def _configuration_name(config_path: str | Path) -> str:
        return ConfigurationDescriptor.from_path(config_path).name

    @staticmethod
    def _configuration_datasets(config_path: str | Path) -> tuple[str, ...]:
        return ConfigurationDescriptor.from_path(config_path).datasets

    @staticmethod
    def _configuration_type(config_path: str | Path) -> str:
        return ConfigurationDescriptor.from_path(config_path).job_type

    @staticmethod
    def _command(
        prefix: Sequence[str],
        python: str,
        config: str,
        arguments: Sequence[str],
    ) -> tuple[str, ...]:
        return (
            *prefix,
            python,
            "-m",
            "lambdaforge",
            "run",
            config,
            *tuple(arguments),
        )
