"""Work-centric LambdaForge command-line boundary."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from lambdaforge.cli.clusters import run_cluster_command
from lambdaforge.cli.common import (
    current_diagnostic_context,
    diagnostic_context,
    print_resources,
    report_error,
)
from lambdaforge.cli.DatasetCommands import DatasetCommands
from lambdaforge.cli.jobs import follow_job_logs, run_job_command
from lambdaforge.cli.parser import build_parser
from lambdaforge.cli.scaffold import initialize
from lambdaforge.controlplane.ClusterCatalog import ClusterCatalog
from lambdaforge.controlplane.ControlPlane import ControlPlane
from lambdaforge.controlplane.Doctor import Doctor
from lambdaforge.controlplane.JobService import JobService
from lambdaforge.controlplane.OverviewService import OverviewService
from lambdaforge.controlplane.ResourceService import ResourceService
from lambdaforge.controlplane.StorageService import StorageService
from lambdaforge.controlplane.SubmissionService import SubmissionService
from lambdaforge.controlplane.WorkService import WorkService
from lambdaforge.diagnostics import DiagnosticContext
from lambdaforge.ProjectContext import ProjectContext
from lambdaforge.reproducibility.SeedProvider import SeedProvider
from lambdaforge.work import WorkConfig


class CommandLineInterface:
    """Parse commands and keep Work as the sole scientific execution route."""

    @classmethod
    def main(cls, argv: Sequence[str] | None = None) -> int:
        supplied = list(argv) if argv is not None else sys.argv[1:]
        supplied = cls._normalize_help(supplied)
        context = DiagnosticContext.from_argv(supplied)
        parent = current_diagnostic_context()
        if parent.arguments:
            context = replace(
                context,
                json_output=context.json_output or parent.json_output,
                debug=context.debug or parent.debug,
                verbose=context.verbose or parent.verbose,
            )
        parsed = (
            supplied
            if supplied[:1] == ["_complete"]
            else [item for item in supplied if item not in {"--debug", "--verbose", "--json"}]
        )
        with diagnostic_context(context):
            try:
                return cls._dispatch(parsed, json_output=context.json_output)
            except SystemExit as error:
                # argparse implements successful help/version rendering by raising
                # SystemExit.  The console-script wrapper handles that, but direct API
                # callers should receive the same ordinary integer result as every other
                # LambdaForge CLI operation.
                if error.code in {None, 0}:
                    return 0
                raise
            except KeyboardInterrupt:
                print(
                    "Operation cancelled; submitted jobs continue until explicitly cancelled.",
                    file=sys.stderr,
                )
                return 130
            except Exception as error:
                return report_error(error)

    @staticmethod
    def _normalize_help(argv: Sequence[str]) -> list[str]:
        """Accept ``help`` in the natural command positions supported by users."""
        values = list(argv)
        if values[:1] == ["_complete"]:
            return values
        if values and values[0] == "help" and "--search" in values:
            return values
        if "help" not in values:
            return values
        return [value for value in values if value != "help"] + ["--help"]

    @classmethod
    def _dispatch(cls, argv: Sequence[str], *, json_output: bool) -> int:
        parser = build_parser()
        arguments = parser.parse_args(argv)
        arguments.json = bool(getattr(arguments, "json", False) or json_output)
        arguments.verbose = bool(getattr(arguments, "verbose", False))
        if arguments.command == "catalog":
            from lambdaforge.integrations.lambdamodels import (
                LambdaModelsUnavailableError,
                describe_component,
                list_components,
            )

            try:
                payload = (
                    describe_component(arguments.operation, category=arguments.kind)
                    if arguments.operation
                    else {
                        "provider": "lambdamodels",
                        "components": list_components(category=arguments.kind),
                    }
                )
            except (LambdaModelsUnavailableError, Exception) as error:
                print(
                    json.dumps(
                        {
                            "schema_version": "operation-error-v1",
                            "error": {"code": type(error).__name__, "message": str(error)},
                        }
                    )
                )
                return 2
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0
        if arguments.command in {"help", "completion", "_complete"}:
            from lambdaforge.cli.discovery import run_discovery_command

            return run_discovery_command(arguments, parser)
        if arguments.command in {"inspect", "diagnose", "watch"}:
            from lambdaforge.cli.inspection import run_inspection_command

            return run_inspection_command(arguments)
        if arguments.command == "studies":
            from lambdaforge.cli.study_extensions import run_study_extension_command

            return run_study_extension_command(arguments)
        if arguments.command == "reports":
            import webbrowser

            from lambdaforge.analysis.ReportViewer import ReportViewer

            viewer = ReportViewer(
                arguments.path,
                jobs=JobService(ClusterCatalog.load(arguments.clusters)),
                max_asset_bytes=arguments.max_asset_mib * 1024 * 1024,
                idle_seconds=arguments.idle_seconds,
            )
            print(viewer.url, flush=True)
            print(
                "Read-only report viewer · Ctrl-C to close · no scientific computation", flush=True
            )
            if arguments.open:
                webbrowser.open_new_tab(viewer.url)
            try:
                viewer.serve()
            except KeyboardInterrupt:
                pass
            finally:
                viewer.close()
            return 0
        if arguments.command == "ai":
            from lambdaforge.cli.ai import run_ai_command

            return run_ai_command(arguments)
        if arguments.command in {"health", "incidents", "monitor"}:
            from lambdaforge.cli.operations import run_operational_command

            return run_operational_command(arguments)
        if arguments.command is None:
            if arguments.json:
                from lambdaforge.api.client import LambdaForgeAPI

                api = LambdaForgeAPI()
                print(
                    json.dumps(
                        {"project": api.project_info(), "capabilities": api.capabilities()},
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                return 0
            parser.print_help()
            return 0
        if arguments.command == "init":
            return initialize(
                arguments.directory,
                force=arguments.force,
                template=arguments.template,
                agents=arguments.agents,
                knowledge=arguments.knowledge,
                interactive=arguments.interactive,
                install_deps=arguments.install_deps,
            )
        if arguments.command == "project":
            project = ProjectContext.discover()
            cls._render(
                project.to_dict(),
                f"Project: {project.project_id}\nRoot: {project.root}",
                arguments.json,
            )
            return 0
        if arguments.command == "queue":
            from lambdaforge.controlplane.ExecutionQueueService import ExecutionQueueService

            catalog = ClusterCatalog.load(arguments.clusters)
            queue_service = ExecutionQueueService(catalog)
            if arguments.remove_pending:
                if not arguments.apply:
                    raise ValueError(
                        "Removing an unstarted ticket requires --apply. "
                        "Use lf cancel JOB_ID for an acknowledged Job."
                    )
                if not any(
                    row["job_id"] == arguments.remove_pending
                    for row in queue_service.snapshot(arguments.on)["entries"]
                ):
                    raise ValueError("No such admission ticket in this project/cluster queue.")
                queue_service.abort(arguments.on, arguments.remove_pending)
            elif arguments.apply:
                raise ValueError("--apply requires --remove-pending JOB_ID.")
            queue_payload = queue_service.snapshot(arguments.on)
            jobs = JobService(catalog)
            lines = []
            queue_payload["entries"] = [
                row
                for row in queue_payload["entries"]
                if arguments.all or row["phase"] not in {"aborted", "released"}
            ]
            for index, item in enumerate(queue_payload["entries"], 1):
                try:
                    record = jobs.get(item["job_id"], refresh=False)
                    state = item.get("last_provider_state", record.state.value)
                    name = record.metadata.get("name", item["job_id"])
                except (KeyError, FileNotFoundError):
                    state, name = item.get("last_provider_state", "not observed"), item["job_id"]
                item.update(position=index, last_known_state=state, name=name)
                lines.append(f"{index:>3}  {name}  {state}  {item['job_id']} ({item['phase']})")
            cls._render(
                queue_payload,
                ("FIFO order · last recorded Job state (not a liveness probe)\n" + "\n".join(lines))
                if lines
                else "No queued Jobs on this project/cluster.",
                arguments.json,
            )
            return 0
        if arguments.command == "seeds":
            if arguments.count < 1:
                raise ValueError("--count must be a positive integer.")
            project = ProjectContext.discover()
            stream = SeedProvider(project).stream(arguments.role)
            payload = {
                **stream.to_dict(),
                "seeds": [value.to_dict() for value in stream.take(arguments.count)],
            }
            human = (
                f"Project seed namespace: {stream.namespace}\n"
                f"Stream: {stream.role} ({stream.version})\n"
                + "\n".join(
                    f"{value.ordinal:>4}  {value.value}" for value in stream.take(arguments.count)
                )
            )
            cls._render(payload, human, arguments.json)
            return 0
        if arguments.command == "config":
            if arguments.config_command != "resolve":
                from lambdaforge.cli.config_authoring import run_config_authoring

                return run_config_authoring(arguments)
            config = WorkConfig.from_yaml(arguments.config)
            payload = config.resolved_configuration()
            selected_format = "json" if arguments.json else arguments.format
            if selected_format == "json":
                print(json.dumps(payload, indent=2))
            elif selected_format == "yaml":
                import yaml

                print(yaml.safe_dump(payload, sort_keys=False))
            else:
                print(cls._resolved_configuration(payload))
            return 0
        if arguments.command in {"validate", "explain"}:
            from lambdaforge.controlplane.ResultDependencyPlanner import ResultDependencyPlanner
            from lambdaforge.data.DatasetService import DatasetService

            lookup = DatasetService.work_input_lookup(
                arguments.config, cluster=arguments.on, catalog_path=arguments.clusters
            )
            catalog = ClusterCatalog.load(
                arguments.clusters, project=ProjectContext.discover(arguments.config)
            )
            planner = ResultDependencyPlanner(JobService(catalog), arguments.on or "local")
            with planner.activate():
                if arguments.command == "validate":
                    validation = WorkConfig.validate_file(arguments.config, dataset_lookup=lookup)
                    cls._render(
                        {**validation.to_dict(), "result_inputs": planner.report},
                        validation.summary() + cls._result_input_summary(planner.report),
                        arguments.json,
                    )
                    return 0 if validation.valid else 2
                config = WorkConfig.from_yaml(arguments.config, dataset_lookup=lookup)
            payload = {**config.explanation(), "result_inputs": planner.report}
            cls._render(payload, cls._explanation(payload), arguments.json)
            return 0
        if arguments.command == "run":
            return cls._run(arguments)
        if arguments.command == "export":
            from lambdaforge.controlplane.StudyExportService import StudyExportService

            catalog = ClusterCatalog.load(arguments.clusters)
            payload = StudyExportService(catalog).export(
                arguments.selector, arguments.output, profile=arguments.profile
            )
            human = (
                f"Exported {payload['name']} to {payload['path']}\n"
                f"Captured state: {payload.get('captured_state', 'unknown')} "
                f"({payload.get('export_kind', 'snapshot')})\n"
                f"Manifest: {payload['manifest']}"
            )
            if payload.get("analysis_report"):
                human += f"\nAnalysis: {payload['analysis_report']}"
            cls._render(
                payload,
                human,
                arguments.json,
            )
            return 0
        if arguments.command == "import":
            from lambdaforge.work.ResultStore import ResultStore

            payload = ResultStore(arguments.results_root).import_export(
                arguments.source, product_root=arguments.products_root, apply=arguments.apply
            )
            cls._render(
                payload,
                f"Study {payload['name']}: {payload['status']}\n"
                f"Captured state: {payload['captured_state']}\n"
                f"Evidence: {payload['path']}\n"
                f"Products: {len(payload['products'])}; no computation will be launched.",
                arguments.json,
            )
            return 0
        if arguments.command == "clusters":
            return run_cluster_command(arguments)
        if arguments.command == "fleets":
            from lambdaforge.cli.fleets import run_fleet_command

            return run_fleet_command(arguments)
        if arguments.command == "jobs":
            return run_job_command(arguments)
        if arguments.command == "datasets":
            arguments.default_cluster_source = None
            return DatasetCommands.run(arguments)
        if arguments.command == "doctor":
            doctor_report = Doctor(ClusterCatalog.load(arguments.clusters)).check(
                arguments.on, config_path=arguments.config
            )
            cls._render(doctor_report.to_dict(), doctor_report.summary(), arguments.json)
            return doctor_report.exit_code
        if arguments.command == "overview":
            return cls._overview(arguments)
        if arguments.command == "resources":
            service = ResourceService(ClusterCatalog.load(arguments.clusters))
            if arguments.report:
                if arguments.processes or arguments.all:
                    raise ValueError(
                        "Resource report cannot combine --processes/--all; "
                        "it reads saved evidence only."
                    )
                from lambdaforge.controlplane.ResourceDiagnosticReport import (
                    ResourceDiagnosticReport,
                )

                report = service.diagnostic_report(
                    cluster=arguments.on,
                    since=arguments.since,
                    until=arguments.until,
                    limit=arguments.limit,
                )
                cls._render(report, ResourceDiagnosticReport.summary(report), arguments.json)
                return 0
            if arguments.since or arguments.until:
                raise ValueError("Resource --since/--until require --report.")
            if arguments.processes:
                resource_payload: Any = service.processes(arguments.on or "local")
            elif arguments.all:
                resource_payload = [value.to_dict() for value in service.all()]
            else:
                resource_payload = service.get(arguments.on or "local").to_dict()
            if arguments.json:
                print(json.dumps(resource_payload, indent=2))
            else:
                print_resources(resource_payload)
            return 0
        if arguments.command == "clean":
            plan = StorageService(ClusterCatalog.load(arguments.clusters)).gc(
                arguments.on,
                apply=arguments.apply,
                environments_only=arguments.environments_only,
                **({"environment_ids": arguments.environment} if arguments.environment else {}),
            )
            cls._render(plan.to_dict(), cls._clean_summary(plan.to_dict()), arguments.json)
            return 0
        if arguments.command == "storage":
            storage_service = StorageService(ClusterCatalog.load(arguments.clusters))
            if arguments.storage_command == "reconcile-gpu":
                report = storage_service.reconcile_gpu(
                    arguments.on, job_id=arguments.job, apply=arguments.apply
                )
                phase = "apply" if arguments.apply else "preview"
                lines = [f"GPU reservation reconciliation ({phase})"]
                for row in report["reservations"]:
                    amount = row["startup_bytes"] / (1024 ** 3)
                    unknown = row.get("unresolved_process_count")
                    lines.append(
                        f"{row['action']}: {row['reservation']} · {row['job']} · {row['gpu']} "
                        f"· {amount:.2f} GiB · {row['reason']}"
                        + (f" ({unknown} unresolved processes)" if unknown else "")
                    )
                    if row.get("unresolved_pids"):
                        pids = ", ".join(map(str, row["unresolved_pids"]))
                        lines.append("  Unresolved PIDs on host: " + pids)
                if report["busy"]:
                    lines.append(f"{len(report['busy'])} admission locks busy; retry the preview.")
                if not report["reservations"]:
                    lines.append("No matching reservations were verified.")
                cls._render(report, "\n".join(lines), arguments.json)
                return 0
            if arguments.storage_command == "repair":
                repair = storage_service.repair(
                    arguments.on,
                    retire_jobs=arguments.retire_job,
                    release_builds=arguments.release_build,
                    apply=arguments.apply,
                )
                cls._render(
                    repair,
                    f"Reference repair {'applied' if arguments.apply else 'preview'}: "
                    f"{len(repair['retired_jobs'])} Job references, "
                    f"{len(repair['released_builds'])} build markers. "
                    "Scientific files are preserved.",
                    arguments.json,
                )
                return 0
            if arguments.storage_command == "status":
                storage_report = storage_service.status(arguments.on)
                if arguments.json:
                    print(json.dumps(storage_report.to_dict(), indent=2))
                else:
                    from lambdaforge.cli.common import print_storage

                    print_storage([storage_report.to_dict()])
                return 0 if storage_report.online else 1
            storage_snapshot = storage_service.reconcile(arguments.on, apply=arguments.apply)
            cls._render(
                storage_snapshot,
                cls._storage_reconcile_summary(storage_snapshot),
                arguments.json,
            )
            return 0
        if arguments.command in {"show", "logs", "cancel", "retry", "delete"}:
            return cls._work_operation(arguments)
        if arguments.command == "results":
            return cls._results(arguments)
        if arguments.command == "products":
            from lambdaforge.cli.products import run_product_command

            return run_product_command(arguments)
        raise ValueError(f"Unknown command: {arguments.command}")

    @staticmethod
    def _run(arguments: Any) -> int:
        from lambdaforge.work.dependency_bindings import parse_bindings

        bindings = parse_bindings(getattr(arguments, "input_ref", []))
        queued = bool(getattr(arguments, "queue", False))
        if queued and (getattr(arguments, "on_fleet", None) or arguments.wait_for_submit):
            raise ValueError(
                "--queue uses asynchronous direct-cluster submission, not Fleet/--wait-for-submit."
            )
        if queued:
            from lambdaforge.controlplane.ExecutionQueueService import ExecutionQueueService

            queue_preview = ExecutionQueueService(ClusterCatalog.load(arguments.clusters)).snapshot(
                arguments.on
            )
        if getattr(arguments, "on_fleet", None):
            if bindings:
                raise ValueError("Declare Fleet dependency inputs in the authored Study YAML.")
            from lambdaforge.controlplane.FleetStudyService import fleet_preflight
            from lambdaforge.execution.ResourceRequest import ResourceRequest

            catalog = ClusterCatalog.load(arguments.clusters)
            fleet = catalog.fleet(arguments.on_fleet)
            config = WorkConfig.from_yaml(arguments.config)
            preview = fleet_preflight(config, catalog, fleet)
            if (
                arguments.rerun
                or arguments.restart
                or arguments.wait_for_submit
                or any(
                    getattr(arguments, option, None)
                    for option in ("resume_execution", "resume_study_path", "accept_code_change")
                )
            ):
                raise ValueError("Fleet execution is asynchronous; restart/rerun are pending.")
            if arguments.dry_run:
                payload = preview
            else:
                handle = SubmissionService(catalog).enqueue(
                    arguments.config,
                    cluster=fleet.coordinator,
                    fleet=fleet.name,
                    resources=ResourceRequest(cpu_cores=1),
                    allow_duplicate=arguments.allow_duplicate,
                )
                payload = {**handle.to_dict(), "target": "fleet:" + fleet.name}
            print(
                json.dumps(payload, indent=2)
                if arguments.json
                else (
                    f"Fleet {fleet.name}: read-only plan; no GPU grant acquired."
                    if arguments.dry_run
                    else f"Submitted {payload['job_id']} to fleet:{fleet.name}"
                )
            )
            return 0
        # Scheduler children invoke the same public CLI.  They execute inline; an interactive
        # top-level invocation is handed to the durable submission worker on every target,
        # including local, so terminal latency does not depend on scientific execution.
        supervised = os.environ.get("LAMBDAFORGE_EXECUTION_MODE") == "worker" or (
            bool(os.environ.get("LAMBDAFORGE_JOB_ID"))
            and os.environ.get("LAMBDAFORGE_BUNDLE") == "1"
        )
        if queued and supervised:
            raise ValueError("A supervised scientific child cannot enqueue itself.")
        if supervised or (arguments.on == "local" and arguments.dry_run):
            from contextlib import ExitStack

            from lambdaforge.controlplane.JobService import JobService
            from lambdaforge.controlplane.ResultDependencyPlanner import ResultDependencyPlanner
            from lambdaforge.work.runner import WorkRunner

            planner = None
            target_capacity: Mapping[str, Any] | None = None
            with ExitStack() as read_scope:
                if arguments.dry_run and not supervised:
                    catalog = ClusterCatalog.load(arguments.clusters)
                    planner = ResultDependencyPlanner(JobService(catalog), "local")
                    read_scope.enter_context(planner.activate())
                config = WorkConfig.from_yaml(
                    arguments.config,
                    input_pins=getattr(arguments, "input_pins", None),
                    input_bindings=bindings,
                )
                if planner is not None:
                    from lambdaforge.controlplane.TargetCapacity import check_target_capacity

                    profile = catalog.get("local")
                    target_capacity = check_target_capacity(
                        profile, planner.jobs.factory.transport(profile), config.resources.gpu_count
                    )
                outcome = WorkRunner().run(
                    config,
                    dry_run=arguments.dry_run,
                    rerun=arguments.rerun,
                    restart=arguments.restart,
                    resume_execution=getattr(arguments, "resume_execution", None),
                    resume_study_path=getattr(arguments, "resume_study_path", None),
                    accept_code_change=getattr(arguments, "accept_code_change", False),
                    accept_operational_changes=getattr(
                        arguments, "accept_operational_changes", False
                    ),
                )
            payload = outcome.to_dict()
            if arguments.dry_run:
                payload["target_capacity"] = target_capacity
                if planner is not None and planner.report:
                    payload["result_inputs"] = planner.report
                if queued:
                    payload["execution_queue"] = queue_preview
            if arguments.json:
                print(json.dumps(payload, indent=2))
            else:
                print(
                    f"{payload['name']}: {payload.get('status', 'planned')} "
                    f"({payload['execution_id']})"
                )
                if arguments.dry_run:
                    print(CommandLineInterface._explanation(config.explanation()))
                    if planner is not None:
                        print(CommandLineInterface._result_input_summary(planner.report))
                    print(CommandLineInterface._capacity_summary(target_capacity))
            return 0 if payload.get("status", "succeeded") == "succeeded" else 4
        if any(
            getattr(arguments, option, None)
            for option in (
                "resume_execution",
                "resume_study_path",
                "accept_code_change",
                "accept_operational_changes",
            )
        ):
            raise ValueError("Use 'lf retry SELECTOR' to recover a managed Study.")
        run_arguments = tuple(
            flag
            for enabled, flag in (
                (arguments.rerun, "--rerun"),
                (arguments.restart, "--restart"),
            )
            if enabled
        )
        if arguments.dry_run or arguments.wait_for_submit:
            plane = ControlPlane(ClusterCatalog.load(arguments.clusters))
            handle, bundle = plane.submit(
                arguments.config,
                cluster=arguments.on,
                dry_run=arguments.dry_run,
                run_arguments=run_arguments,
                allow_duplicate=arguments.allow_duplicate,
                input_bindings=bindings,
            )
            payload = {"job": handle.to_dict(), "bundle": bundle.to_dict()}
            if arguments.dry_run:
                payload["preflight"] = bundle.configuration_preview or WorkConfig.from_yaml(
                    arguments.config,
                    input_bindings=bindings,
                    dataset_lookup=(
                        bundle.dataset_input_ids.__getitem__ if bundle.dataset_input_ids else None
                    ),
                ).preflight()
                payload["target_capacity"] = plane.jobs.store.get(handle.job_id).metadata.get(
                    "target_capacity"
                )
                if queued:
                    payload["execution_queue"] = queue_preview
        else:
            handle = SubmissionService(ClusterCatalog.load(arguments.clusters)).enqueue(
                arguments.config,
                cluster=arguments.on,
                run_arguments=run_arguments,
                allow_duplicate=arguments.allow_duplicate,
                input_bindings=bindings,
                execution_queue=queued,
            )
            payload = handle.to_dict()
            if queued:
                payload["execution_queue"] = True
        print(
            json.dumps(payload, indent=2)
            if arguments.json
            else ("Accepted for sequential queue; preparing " if queued else "Submitted ")
            + str(payload.get("job_id", payload))
        )
        if arguments.dry_run and not arguments.json:
            if bundle.result_plan:
                print(CommandLineInterface._result_input_summary(bundle.result_plan))
            else:
                print(
                    CommandLineInterface._explanation(
                        WorkConfig.from_yaml(
                            arguments.config, input_bindings=bindings
                        ).explanation()
                    )
                )
            print(CommandLineInterface._capacity_summary(payload.get("target_capacity")))
        return 0

    @staticmethod
    def _overview(arguments: Any) -> int:
        catalog = ClusterCatalog.load(arguments.clusters)
        service = OverviewService(catalog)
        payload = service.snapshot()
        if arguments.json:
            print(json.dumps(payload, indent=2), flush=True)
        else:
            works = payload.get("work", {}).get("items", [])
            print("WORK  TARGET  STATE  PROGRESS")
            for work in works:
                print(
                    f"{work.get('name', '-'):<24} {work.get('cluster', '-'):<12} "
                    f"{work.get('state', '-'):<10} {work.get('progress', '-')}"
                )
        return 0

    @staticmethod
    def _work_operation(arguments: Any) -> int:
        from lambdaforge.work.ResultStore import ResultStore

        catalog = ClusterCatalog.load(arguments.clusters)
        works = WorkService(catalog)
        local = ResultStore()
        if arguments.command in {"show", "delete"}:
            try:
                if arguments.command == "show" and arguments.study_run:
                    raise KeyError(arguments.selector)
                payload = (
                    local.select(arguments.selector)
                    if arguments.command == "show"
                    else local.delete(arguments.selector, apply=arguments.apply)
                )
                payload.pop("_manifest_path", None)
            except KeyError:
                if arguments.command == "show":
                    remote_work = works.show(arguments.selector)
                    jobs = JobService(catalog)
                    if arguments.study_run:
                        payload = jobs.study_run(
                            remote_work.primary_job_id,
                            arguments.study_run,
                            tail=arguments.tail,
                            curve_points=arguments.curve_points,
                        )
                        print(
                            json.dumps(payload, indent=2)
                            if arguments.json
                            else CommandLineInterface._render_study_run(payload)
                        )
                        return 0
                    scientific = jobs.scientific_result(remote_work.primary_job_id)
                    payload = {
                        **remote_work.to_dict(),
                        "study": jobs.study(remote_work.primary_job_id),
                        "scientific_result_path": (
                            scientific.get("path") if scientific is not None else None
                        ),
                        "failure": (scientific.get("failure") if scientific is not None else None),
                        "failures": (
                            scientific.get("failures", []) if scientific is not None else []
                        ),
                    }
                else:
                    payload = works.delete(arguments.selector, apply=arguments.apply)
        elif arguments.command in {"logs", "retry"}:
            try:
                local_record = local.select(arguments.selector)
            except KeyError:
                local_record = None
            if local_record is not None:
                if arguments.command == "logs":
                    if arguments.study_run:
                        if arguments.follow:
                            raise ValueError(
                                "Inspect the exact Run with `lf logs WORK --run KEY`. Clients "
                                "can poll "
                                "'lf show WORK --run KEY --json'."
                            )
                        selected = works.show(arguments.selector)
                        detail = JobService(catalog).study_run(
                            selected.primary_job_id,
                            arguments.study_run,
                            tail=arguments.tail,
                            curve_points=arguments.curve_points,
                        )
                        if arguments.json:
                            print(json.dumps(detail, indent=2))
                        else:
                            log = str(detail["log"])
                            print(log, end="" if log.endswith("\n") else "\n")
                        return 0
                    context = current_diagnostic_context()
                    report = local.log_report(
                        arguments.selector,
                        tail=arguments.tail,
                        include_traceback=context.debug or context.verbose,
                    )
                    if arguments.json:
                        print(json.dumps(report, indent=2))
                    else:
                        print(report["text"], end="")
                    return 0
                if local_record.get("status") == "succeeded":
                    raise ValueError(
                        "A successful local Work is not retryable; use 'lf run CONFIG --rerun' "
                        "for a deliberate new Execution."
                    )
                try:
                    managed = works.show(arguments.selector)
                except KeyError:
                    managed = None
                if managed is not None:
                    payload = (
                        JobService(catalog)
                        .retry(
                            managed.primary_job_id,
                            dry_run=arguments.dry_run,
                            accept_code_change=arguments.accept_code_change,
                            accept_operational_changes=arguments.accept_operational_changes,
                            config=getattr(arguments, "config", None),
                        )
                        .to_dict()
                    )
                    print(json.dumps(payload, indent=2))
                    return 0
                configuration = (
                    WorkConfig.from_yaml(arguments.config)
                    if getattr(arguments, "config", None) is not None
                    else local.configuration(arguments.selector)
                )
                is_study = any(
                    definition.study_expected
                    for level in configuration.levels
                    for definition in level.runs
                )
                from lambdaforge.work.runner import WorkRunner

                outcome = WorkRunner().run(
                    configuration,
                    dry_run=arguments.dry_run,
                    resume_execution=(
                        Path(str(local_record["execution_dir"])) if is_study else None
                    ),
                    accept_code_change=arguments.accept_code_change,
                    accept_operational_changes=arguments.accept_operational_changes,
                )
                payload = outcome.to_dict()
                if arguments.dry_run and is_study:
                    from lambdaforge.work.recovery import fixed_recovery_preview

                    if configuration.levels[0].runs[0].search_policy is None:
                        payload["recovery_plan"] = fixed_recovery_preview(
                            Path(str(local_record["execution_dir"]))
                        )
            else:
                selected = works.show(arguments.selector)
                job_id = selected.primary_job_id
                jobs = JobService(catalog)
                if arguments.command == "logs":
                    if arguments.study_run:
                        if arguments.follow:
                            raise ValueError(
                                "Inspect the exact Run with `lf logs WORK --run KEY`. Clients "
                                "can poll "
                                "'lf show WORK --run KEY --json'."
                            )
                        detail = jobs.study_run(
                            job_id,
                            arguments.study_run,
                            tail=arguments.tail,
                            curve_points=arguments.curve_points,
                        )
                        if arguments.json:
                            print(json.dumps(detail, indent=2))
                        else:
                            log = str(detail["log"])
                            print(log, end="" if log.endswith("\n") else "\n")
                        return 0
                    if arguments.follow:
                        return follow_job_logs(jobs, job_id, tail=arguments.tail)
                    context = current_diagnostic_context()
                    report = jobs.log_report(
                        job_id,
                        tail=arguments.tail,
                        include_traceback=context.debug or context.verbose,
                    )
                    if arguments.json:
                        print(json.dumps(report, indent=2))
                    else:
                        print(report["text"], end="")
                    return 0
                payload = jobs.retry(
                    job_id,
                    dry_run=arguments.dry_run,
                    accept_code_change=arguments.accept_code_change,
                    config=getattr(arguments, "config", None),
                    accept_operational_changes=arguments.accept_operational_changes,
                ).to_dict()
        else:
            payload = works.cancel(arguments.selector)
        if arguments.command == "show" and not arguments.json:
            from lambdaforge.runtime.AdmissionDiagnostics import study_admission_lines

            for line in study_admission_lines(payload.get("study") or {}, payload.get("state", "")):
                print(line)
        print(json.dumps(payload, indent=2))
        return 0

    @staticmethod
    def _render_study_run(detail: Mapping[str, Any]) -> str:
        """Render one Run summary with its durable artifact locations."""
        lines = [
            f"LambdaForge Run {detail.get('key', 'unknown')}",
            f"State: {detail.get('state', 'unknown')}",
            f"Trial: {detail.get('trial', '-')}  Seed: {detail.get('seed', 'none')}  "
            f"GPU: {detail.get('gpu_index', '-')}",
        ]
        parameters = detail.get("parameters")
        if isinstance(parameters, Mapping) and parameters:
            lines.extend(("", "PARAMETERS"))
            lines.extend(f"  {name}: {value}" for name, value in sorted(parameters.items()))
        lines.extend(("", "ARTIFACTS"))
        artifacts = detail.get("artifacts", ())
        if isinstance(artifacts, Sequence) and not isinstance(artifacts, str | bytes):
            visible = [value for value in artifacts if isinstance(value, Mapping)]
        else:
            visible = []
        if not visible:
            lines.append("  No finalized managed artifacts are recorded for this Run.")
        for artifact in visible:
            size = artifact.get("size_bytes")
            size_text = f"{size} bytes" if isinstance(size, int) else "size unavailable"
            media_type = artifact.get("media_type") or "unspecified media type"
            lines.extend(
                (
                    f"  {artifact.get('name', 'artifact')} "
                    f"[{artifact.get('role', 'artifact')}; {media_type}; {size_text}]",
                    f"    Path: {artifact.get('path', 'unavailable')}",
                )
            )
            published = artifact.get("published_path")
            managed = artifact.get("managed_path")
            if published and managed and published != managed:
                lines.append(f"    Managed source: {managed}")
        paths = detail.get("paths")
        if isinstance(paths, Mapping):
            lines.extend(("", "EVIDENCE"))
            lines.append(f"  Result: {paths.get('result') or 'unavailable'}")
            lines.append(f"  Log: {paths.get('log') or 'unavailable'}")
        lines.extend(("", "Use --json for curves, metrics, checksums and complete metadata."))
        return "\n".join(lines)

    @staticmethod
    def _results(arguments: Any) -> int:
        from lambdaforge.work.ResultStore import ResultStore

        store = ResultStore(arguments.root)
        if arguments.result_command == "table":
            from lambdaforge.cli.result_tables import run_result_table

            return run_result_table(arguments, store)
        if arguments.result_command == "materialize":
            from lambdaforge.controlplane.DependencyMaterialization import DependencyMaterialization

            print(
                json.dumps(
                    DependencyMaterialization(ClusterCatalog.load(arguments.clusters)).materialize(
                        arguments.selector,
                        cluster=arguments.on,
                        kind="result",
                        apply=arguments.apply,
                        source_root=arguments.root,
                    ),
                    indent=2,
                )
            )
            return 0
        if (
            arguments.result_command in {"show", "preview-output"}
            and arguments.root is None
            and arguments.selector.startswith("job-")
        ):
            jobs = JobService(ClusterCatalog.load(arguments.clusters))
            try:
                record = jobs.get(arguments.selector, refresh=False)
            except FileNotFoundError:
                pass
            else:
                preview = arguments.result_command == "preview-output"
                value = jobs.work_result_view(
                    record.job_id,
                    view="outputs" if preview else arguments.view or "overview",
                    run_id=arguments.run_id,
                    attempt=arguments.attempt,
                    **({"artifact_preview": arguments.name} if preview else {}),
                )
                if preview and not arguments.json:
                    print(str(value["notice"]) + "\n" + str(value.get("content") or ""))
                else:
                    print(json.dumps(value, indent=2))
                return 0
        if arguments.result_command == "preview-output":
            value = store.output_preview(
                arguments.selector,
                arguments.name,
                run_id=arguments.run_id,
                attempt=arguments.attempt,
            )
            print(
                json.dumps(value, indent=2)
                if arguments.json
                else (str(value["notice"]) + "\n" + str(value.get("content") or ""))
            )
            return 0
        if arguments.result_command == "reference":
            print(
                json.dumps(
                    store.reference(
                        arguments.selector,
                        product=arguments.product,
                        artifact=arguments.artifact,
                        run=arguments.run,
                        attempt=arguments.attempt,
                    ),
                    indent=2,
                )
            )
            return 0
        if arguments.result_command == "show" and arguments.view:
            print(
                json.dumps(
                    store.view(
                        arguments.selector,
                        view=arguments.view,
                        run_id=arguments.run_id,
                        attempt=arguments.attempt,
                    ),
                    indent=2,
                )
            )
            return 0
        if arguments.result_command == "replay":
            payload = store.resource_replay(arguments.selector, policy=arguments.policy)
            if arguments.json:
                print(json.dumps(payload, indent=2))
            else:
                metrics = payload["metrics"]
                print(
                    f"Resource replay · {payload['policy']} · {payload['events']} events · "
                    f"mean concurrency/GPU={metrics['mean_active_runs_per_gpu']:.3g}"
                )
                divergence = payload.get("counterfactual_divergence")
                print(
                    "No counterfactual divergence."
                    if divergence is None
                    else (
                        f"Divergence at {divergence['elapsed_seconds']:.3g}s; "
                        "later values are simulated."
                    )
                )
            return 0
        if arguments.result_command == "analyze":
            payload = store.analysis(arguments.selector, recompute=arguments.recompute)
            if arguments.json:
                print(json.dumps(payload, indent=2))
            else:
                winner = payload.get("winner", {}).get("screening_winner")
                print(
                    f"{payload['source']['status'].title()} Study Analysis · "
                    f"{payload['summary']['complete_candidate_count']} complete candidates"
                )
                if winner:
                    print(
                        f"Screening winner: trial {winner['trial']} "
                        f"objective={winner['mean']:.6g} n={winner['n']}"
                    )
                print(f"Findings: {len(payload.get('findings', []))}")
            return 0
        if arguments.result_command == "report":
            path = store.report(
                arguments.selector,
                arguments.output,
                recompute=arguments.recompute,
            )
            print(path)
            return 0
        if arguments.result_command == "compare":
            print(
                json.dumps(
                    store.compare(
                        tuple(arguments.selectors),
                        metric=arguments.metric,
                        mode=arguments.mode,
                    ),
                    indent=2,
                )
            )
            return 0
        records = [
            {key: value for key, value in record.items() if key != "_manifest_path"}
            for record in store.list()
        ]
        if arguments.result_command == "list":
            result_payload: Any = records
        else:
            selected = [
                item
                for item in records
                if arguments.selector
                in {
                    item.get("name"),
                    item.get("execution_id"),
                    item.get("scientific_fingerprint"),
                }
            ]
            if len(selected) != 1:
                raise ValueError(
                    f"Result selector must identify exactly one execution; found {len(selected)}."
                )
            result_payload = selected[0]
            analysis = store.analysis_summary(arguments.selector)
            if analysis is not None:
                result_payload = {**result_payload, "analysis": analysis}
        print(json.dumps(result_payload, indent=2))
        return 0

    @staticmethod
    def _render(payload: Mapping[str, Any], human: str, as_json: bool) -> None:
        print(json.dumps(payload, indent=2) if as_json else human)

    @staticmethod
    def _capacity_summary(inventory: Mapping[str, Any] | None) -> str:
        if inventory and inventory.get("reliable") is True:
            return f"Target capacity checked: {inventory.get('allocatable_gpus')} exposed GPUs."
        return "Target capacity not checked: no reliable direct-host inventory is available."

    @staticmethod
    def _result_input_summary(rows: Sequence[Mapping[str, Any]]) -> str:
        lines = []
        for row in rows:
            lines.append(
                f"{row['execution']} · {row['evidence_id']} · {row['cluster']} · {row['placement']}"
            )
            lines.extend(
                f"  {item['run_id']} / Attempt {item['attempt']}: "
                f"{item['name']} ({item['size_bytes']} bytes)"
                for item in row.get("artifacts", ())
            )
        return "\nHistorical inputs:\n" + "\n".join(lines) if lines else ""

    @staticmethod
    def _explanation(payload: Mapping[str, Any]) -> str:
        lines = [f"Work: {payload['name']}", f"Planned Runs: {payload['planned_runs']}"]
        for level_number, level in enumerate(payload["levels"], 1):
            lines.append(f"Level {level_number}:")
            for run in level:
                lines.append(f"  {run['name']}: {run['class']} ({run['runs']} Run(s))")
                for parameter in run["parameters"]:
                    state = (
                        "required" if parameter["required"] else f"default={parameter['default']!r}"
                    )
                    lines.append(f"    {parameter['name']}: {parameter['type']} ({state})")
                facts = run.get("preflight", {})
                lines.append(
                    f"    Design: {facts.get('candidates')} candidates × "
                    f"{len(facts.get('shared_seeds', []))} shared seeds; "
                    f"{facts.get('required_runs')} required Runs; "
                    f"{facts.get('requested_gpus')} requested GPUs."
                )
                lines.append(
                    f"    Study time budget: {facts.get('study_time_budget_seconds')} seconds; "
                    f"scheduler wall-time: {facts.get('scheduler_wall_time_seconds')} seconds."
                )
                lines.append(
                    f"    Shared seeds: {facts.get('shared_seeds')}; "
                    f"replication: {facts.get('replication')}; "
                    f"maximum parallelism: {facts.get('max_parallel') or 'auto'}."
                )
                resources = run.get("resources", {})
                execution = run.get("execution", {})
                lines.append(
                    f"    Per-Work allocation: CPU={resources.get('cpu_cores')}, "
                    f"RAM={resources.get('ram_bytes')} bytes, GPU={resources.get('gpu_count')}, "
                    f"VRAM admission floor={resources.get('gpu_memory_bytes')} bytes."
                )
                lines.append(
                    f"    Admission ceilings: {execution.get('max_parallel', 'auto')} total, "
                    f"{execution.get('runs_per_gpu', 'auto')} per granted GPU; "
                    "not guaranteed simultaneous capacity."
                )
                if facts.get("reference") is not None:
                    lines.append(f"    Reference candidate: {facts['reference']}.")
                if facts.get("design_kind") == "adaptive":
                    lines.append(f"    Count scope: {facts.get('count_scope')}.")
                branches = facts.get("conditional_branches", {})
                if branches:
                    lines.append(
                        "    Branches: "
                        + ", ".join(
                            f"{item['value']}={item['candidates']}" for item in branches["counts"]
                        )
                    )
        facts = payload.get("preflight", {})
        seconds = facts.get("scheduler_wall_time_seconds")
        if seconds is not None:
            lines.append(
                f"Outer scheduler ceiling: {seconds / 3600:g} hours ({seconds / 86400:g} days)."
            )
        lines.append(str(facts.get("target_capacity", "")))
        return "\n".join(lines) + CommandLineInterface._result_input_summary(
            payload.get("result_inputs", ())
        )

    @staticmethod
    def _resolved_configuration(payload: Mapping[str, Any]) -> str:
        lines = [f"Resolved Work configuration · {payload.get('name', 'unnamed')}"]
        for level_number, level in enumerate(payload.get("levels", ()), 1):
            for item in level:
                design = item.get("design", {})
                search = item.get("search") or {}
                execution = item.get("execution", {})
                resources = item.get("resources", {})
                source = design.get("seed_source", {})
                first = next(iter(source.get("resolved", ())), None)
                lines.extend(
                    (
                        "",
                        f"Level {level_number} · {item.get('name')}",
                        f"  Study type: {item.get('study_type')}",
                        f"  Goal: {design.get('goal', 'not applicable')}",
                        f"  Seed source: {source.get('kind', 'none')} "
                        f"{source.get('stream_version', '')}",
                        (
                            f"  First seed: #{first.get('ordinal')} -> {first.get('value')}"
                            if isinstance(first, Mapping)
                            else "  First seed: not applicable"
                        ),
                        f"  Replication: {design.get('replication', 'single')}",
                        f"  Candidate budget: {search.get('trials') or 'convergence-controlled'}",
                        f"  Stop: {(search.get('stop') or {}).get('mode', 'not applicable')}",
                        f"  GPU packing: {execution.get('runs_per_gpu', 'auto')}",
                        f"  Global parallelism: {execution.get('max_parallel', 'auto')}",
                        f"  Hard resources: cpu={resources.get('cpu_cores')} "
                        f"gpu={resources.get('gpu_count')} "
                        f"time={resources.get('runtime_seconds')}",
                    )
                )
        return "\n".join(lines)

    @staticmethod
    def _storage_reconcile_summary(payload: Mapping[str, Any]) -> str:
        lines = [
            f"Storage measured on {payload['cluster']}; "
            + ("diagnostic ledger updated." if payload["applied"] else "read-only preview."),
            f"Ledger: {payload['ledger_path']}",
            "category                 bytes      files    delta bytes  delta files",
        ]
        for name, usage in payload["categories"].items():
            drift = payload["drift"][name]
            lines.append(
                f"{name:<20} {usage['bytes']:>12} {usage['files']:>10} "
                f"{drift['bytes_delta']:>+14} {drift['files_delta']:>+12}"
            )
        if not payload["baseline_available"]:
            lines.append("No previous baseline: deltas show the initial measurement.")
        lines.append(
            "Overlapping categories are not additive; physical free space is authoritative."
        )
        return "\n".join(lines)

    @staticmethod
    def _clean_summary(payload: Mapping[str, Any]) -> str:
        count = len(payload.get("candidates", []))
        reclaimable = payload.get("reclaimable_bytes", 0)
        lines = [
            (
                f"Safe storage cleanup: {payload.get('reclaimed_bytes', 0)} bytes reclaimed "
                f"({count} planned entries; busy references remain protected)."
                if payload.get("applied")
                else f"Would remove {count} safe storage entries ({reclaimable} bytes)."
            )
        ]
        for category, item in payload.get("categories", {}).items():
            lines.append(
                f"  {category.replace('_', ' ')}: {item['reclaimable_bytes']} bytes "
                f"({item['items']} entries)"
            )
        if payload.get("protected_items"):
            lines.append(
                f"Protected: {len(payload['protected_items'])} referenced or owned entries."
            )
        if payload.get("quota_unresolved_bytes"):
            lines.append(
                f"Quota remains exceeded by {payload['quota_unresolved_bytes']} protected bytes."
            )
        usage = payload.get("environment_usage", {})
        if usage:
            lines.append(
                f"Environments: {payload.get('environment_count', 0)}; "
                f"apparent {usage.get('bytes', 0)} bytes; unique allocated "
                f"file blocks {usage.get('allocated_bytes', 0)} bytes."
            )
            lines.append(
                "Estimated releasable file blocks: "
                f"{payload.get('reclaimable_allocated_bytes', 0)} bytes "
                "(hard links counted once)."
            )
        if payload.get("blocked_reason"):
            lines.append(str(payload["blocked_reason"]))
        for issue in payload.get("reference_issues", ()):
            lines.append(
                f"  {issue.get('job_id', issue.get('path', 'ownership'))}: "
                f"{issue['reason']}. {issue['action']} "
                f"--on {payload.get('cluster', 'local')}"
            )
        return "\n".join(lines)
