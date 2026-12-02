"""Bridge between LambdaForge Work runtime services and LambdaTrain public APIs.

LambdaForge owns outer research configuration, authoritative effective resource
grants, managed datasets, cancellation, checkpoint placement, and Study/HPO
observations. LambdaTrain owns learning semantics, validation, losses, metrics,
objectives, and multi-stage procedures.
"""

from __future__ import annotations

import importlib
import json
import math
from collections import OrderedDict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lambdaforge.runtime.EffectiveResourceGrant import (
    EffectiveResourceGrant,
    resolve_effective_resource_grant,
    restrict_effective_grant,
)
from lambdaforge.runtime.EffectiveResourceGrant import (
    parse_visible_gpu_tokens as parse_visible_gpu_tokens,
)

if TYPE_CHECKING:
    from lambdaforge.work.models import WorkInput, WorkResources
    from lambdaforge.work.Work import Work


class LambdaTrainUnavailableError(ImportError):
    """Raised when a learning Work requires LambdaTrain which is not installed."""


def to_lambdatrain_resource_grant(grant: EffectiveResourceGrant) -> Any:
    """Convert core ``EffectiveResourceGrant`` into ``lambdatrain.core.ResourceGrant``."""
    lt = require_lambdatrain()
    return lt.ResourceGrant(
        accelerator=grant.accelerator,
        visible_devices=grant.local_indices,
        max_cpu_threads=grant.max_cpu_threads,
        max_dataloader_workers=grant.max_dataloader_workers,
        memory_limit_mb=grant.memory_limit_mb,
    )


@dataclass(frozen=True, slots=True)
class ObjectiveBinding:
    """Explicit selection of one learning observation for Forge HPO/Study consumption."""

    metric: str
    target_name: str | None = None
    population: str | None = None
    stage_id: str | None = None
    window: str | None = None

    def matches(
        self,
        *,
        metric: str,
        population: str | None,
        stage_id: str | None,
        window: str | None = None,
    ) -> bool:
        if metric != self.metric:
            return False
        if self.population is not None and population != self.population:
            return False
        if self.stage_id is not None and stage_id != self.stage_id:
            return False
        if self.window is not None and window != self.window:
            return False
        return True


def is_available() -> bool:
    """Return True if ``lambdatrain`` can be imported without importing heavy backends."""
    try:
        importlib.import_module("lambdatrain")
    except ImportError:
        return False
    return True


def require_lambdatrain() -> Any:
    """Import and return the ``lambdatrain`` top-level module or raise a clear error."""
    try:
        return importlib.import_module("lambdatrain")
    except ImportError as error:
        raise LambdaTrainUnavailableError(
            "LambdaTrain is the official learning engine for LambdaForge and is not installed "
            "in this environment. Install an authorized LambdaTrain wheel or exact revision, "
            "or prepare a managed environment declaring LambdaTrain."
        ) from error


def validate_trainer_config(spec: Mapping[str, Any]) -> Any:
    """Delegate TrainerConfig validation to LambdaTrain's public parser."""
    lt = require_lambdatrain()
    return lt.TrainerConfig.from_mapping(dict(spec))


def validate_procedure_config(
    spec: Mapping[str, Any],
    *,
    catalog: Any = None,
    callables: Mapping[str, Any] | None = None,
) -> Any:
    """Delegate declarative LearningProcedure validation to LambdaTrain."""
    require_lambdatrain()
    cfg_mod = importlib.import_module("lambdatrain.config")
    return cfg_mod.build_procedure_from_mapping(
        dict(spec),
        catalog=catalog,
        callables=callables,
    )


def validate_learning_spec(
    spec: Mapping[str, Any],
    *,
    validate_model_with_lambdamodels: bool = True,
) -> dict[str, Any]:
    """Validate a declarative learning specification by delegating to owning libraries."""
    lt = require_lambdatrain()
    cfg_mod = importlib.import_module("lambdatrain.config")
    summary: dict[str, Any] = {"validated": True, "components": {}}

    if "trainer" in spec and spec["trainer"] is not None:
        trainer_cfg = lt.TrainerConfig.from_mapping(dict(spec["trainer"]))
        summary["components"]["trainer"] = {
            "backend": trainer_cfg.backend,
            "max_epochs": trainer_cfg.max_epochs,
            "batch_size": trainer_cfg.batch_size,
        }

    if "objective" in spec and isinstance(spec["objective"], Mapping):
        cfg_mod.build_objective_from_mapping(dict(spec["objective"]))
        summary["components"]["objective"] = {"validated": True}

    if "metrics" in spec and spec["metrics"] is not None:
        raw_metrics = spec["metrics"]
        if isinstance(raw_metrics, Mapping):
            items = list(raw_metrics.values())
        elif isinstance(raw_metrics, Sequence) and not isinstance(raw_metrics, (str, bytes)):
            items = list(raw_metrics)
        else:
            raise TypeError("Learning spec 'metrics' must be a sequence or mapping.")
        for item in items:
            if isinstance(item, Mapping):
                cfg_mod.build_metric_spec_from_mapping(dict(item))
        summary["components"]["metrics"] = {"count": len(items), "validated": True}

    if (
        validate_model_with_lambdamodels
        and "model" in spec
        and isinstance(spec["model"], Mapping)
        and "type" in spec["model"]
    ):
        from lambdaforge.integrations.lambdamodels import catalog as lm_catalog

        if lm_catalog.is_available():
            lm_catalog.validate_component_config(spec["model"])
            summary["components"]["model"] = {
                "provider": "lambdamodels",
                "type": spec["model"]["type"],
                "validated": True,
            }

    return summary


def build_resource_grant(
    work_resources: WorkResources | None = None,
    *,
    accelerator: str = "auto",
    granted_gpu_tokens: Sequence[str] | None = None,
    available_cpu_ids: Sequence[int] | None = None,
    strict: bool = False,
) -> Any:
    """Build ``lambdatrain.core.ResourceGrant`` from the core authoritative effective grant."""
    effective = resolve_effective_resource_grant(
        work_resources,
        accelerator=accelerator,
        granted_gpu_tokens=granted_gpu_tokens,
        available_cpu_ids=available_cpu_ids,
        strict=strict,
    )
    return to_lambdatrain_resource_grant(effective)


class ForgeCancellationBridge:
    """Synchronize Forge's cooperative ``Work.stop_requested`` into ``CancellationToken``."""

    def __init__(self, work: Work | None = None) -> None:
        lt = require_lambdatrain()
        self._work = work
        self.token = lt.CancellationToken()

    def sync(self) -> bool:
        """Propagate Forge cooperative stop into the LambdaTrain token."""
        if self._work is not None and not self.token.is_cancelled:
            try:
                if self._work.stop_requested:
                    self.token.cancel(reason="forge_stop_requested")
            except RuntimeError:
                pass
        return bool(self.token.is_cancelled)


class ForgeTelemetrySink:
    """Consume LambdaTrain ``LearningEvent`` telemetry into Forge Work metrics & logs.

    - Preserves full scientific observation identity:
      ``(operation_id, procedure_id, stage_id, iteration, fold, seed, population,
      window, epoch, step, metric)`` — never drops distinct optimizer steps within
      the same epoch.
    - Never treats ``undefined``/``not_scheduled``/``unavailable``/``failed``
      metrics as successful scalar observations.
    - Deduplicates summary events against already-emitted ``METRIC_OBSERVED``
      observations for the same epoch/population/stage without losing step-level
      measurements.
    - Streams every event incrementally to ``telemetry_path`` and bounds all
      in-memory collections (events, records, scalars, dedup LRU).
    - Invokes ``on_checkpoint_published`` immediately at the committed-generation
      boundary so checkpoints survive abrupt interruption.
    """

    def __init__(
        self,
        work: Work | None = None,
        *,
        cancellation: ForgeCancellationBridge | None = None,
        telemetry_path: str | Path | None = None,
        objective_bindings: Sequence[ObjectiveBinding] = (),
        on_checkpoint_published: Callable[[dict[str, Any]], None] | None = None,
        max_in_memory_events: int = 256,
        max_in_memory_records: int = 512,
    ) -> None:
        self._work = work
        self._cancellation = cancellation
        self.telemetry_path = Path(telemetry_path) if telemetry_path is not None else None
        self.objective_bindings = tuple(objective_bindings)
        self._on_checkpoint_published = on_checkpoint_published
        self._max_records = max(1, int(max_in_memory_records))
        self._recent_events: deque[dict[str, Any]] = deque(maxlen=max(1, max_in_memory_events))
        self._observed_records: deque[dict[str, Any]] = deque(maxlen=self._max_records)
        self._observed_scalars: OrderedDict[str, deque[tuple[int | None, float]]] = OrderedDict()
        self._max_series = 256
        self._published_checkpoints: deque[dict[str, Any]] = deque(maxlen=self._max_records)
        self.event_count: int = 0
        self._seen_exact: OrderedDict[tuple[Any, ...], None] = OrderedDict()
        self._seen_epoch_metrics: OrderedDict[tuple[Any, ...], None] = OrderedDict()
        self._max_seen = max(256, self._max_records * 4)
        if self.telemetry_path is not None:
            self.telemetry_path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def events(self) -> list[dict[str, Any]]:
        """Bounded recent events view (full history streams to ``telemetry_path``)."""
        return list(self._recent_events)

    @property
    def observed_records(self) -> list[dict[str, Any]]:
        """Bounded recent structured metric observations."""
        return list(self._observed_records)

    @property
    def observed_scalars(self) -> dict[str, list[tuple[int | None, float]]]:
        """Bounded recent scalar series per scoped metric key."""
        return {k: list(v) for k, v in self._observed_scalars.items()}

    @property
    def published_checkpoints(self) -> list[dict[str, Any]]:
        """Bounded recent published checkpoint generations."""
        return list(self._published_checkpoints)

    def emit(self, event: Any) -> None:
        """Implement ``lambdatrain.core.TelemetrySinkProtocol.emit``."""
        if self._cancellation is not None:
            self._cancellation.sync()

        record = event.to_dict() if hasattr(event, "to_dict") else {"raw": str(event)}
        self.event_count += 1
        self._recent_events.append(record)
        self._stream_to_disk(record)

        kind = str(record.get("kind", ""))
        raw_payload = record.get("payload")
        payload: Mapping[str, Any] = raw_payload if isinstance(raw_payload, Mapping) else {}
        epoch = self._optional_int(record.get("epoch"))
        step = self._optional_int(record.get("step"))
        population = str(record["population"]) if record.get("population") else None
        stage_id = str(record["stage_id"]) if record.get("stage_id") else None

        if kind == "metric_observed":
            self._handle_metric_observed(
                record, payload, epoch=epoch, step=step, population=population, stage_id=stage_id
            )
        elif kind in {"epoch_completed", "evaluation_completed", "stage_completed"}:
            self._handle_summary_event(
                record, payload, epoch=epoch, step=step, population=population, stage_id=stage_id
            )
        elif kind == "checkpoint_published":
            ckpt_entry = {
                "checkpoint_id": payload.get("checkpoint_id"),
                "kind": payload.get("kind"),
                "epoch": epoch,
                "step": step,
                "stage_id": stage_id,
                "operation_id": record.get("operation_id"),
                "sha256": payload.get("sha256"),
            }
            self._published_checkpoints.append(ckpt_entry)
            if self._on_checkpoint_published is not None:
                self._on_checkpoint_published(ckpt_entry)

        if self._work is not None and kind in {"fit_started", "fit_completed", "stage_completed"}:
            try:
                label = f"{kind} ({stage_id})" if stage_id else kind
                self._work.log(f"[LambdaTrain] {label}")
            except RuntimeError:
                pass

    def _stream_to_disk(self, record: Mapping[str, Any]) -> None:
        if self.telemetry_path is None:
            return
        with self.telemetry_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, sort_keys=True, default=str) + "\n")

    def _handle_metric_observed(
        self,
        record: Mapping[str, Any],
        payload: Mapping[str, Any],
        *,
        epoch: int | None,
        step: int | None,
        population: str | None,
        stage_id: str | None,
    ) -> None:
        metric_name = str(payload.get("metric") or payload.get("name") or "").strip()
        if not metric_name:
            return
        status = str(payload.get("status", "computed"))
        raw_value = payload.get("scalar", payload.get("value"))
        window = str(payload["window"]) if payload.get("window") else None
        structured = {
            "operation_id": record.get("operation_id"),
            "procedure_id": record.get("procedure_id"),
            "stage_id": stage_id,
            "iteration": record.get("iteration"),
            "fold": record.get("fold"),
            "seed": record.get("seed"),
            "population": population,
            "epoch": epoch,
            "step": step,
            "metric": metric_name,
            "status": status,
            "scalar": float(raw_value) if self._is_finite_number(raw_value) else None,
            "valid_support": payload.get("valid_support"),
            "total_support": payload.get("total_support"),
            "undefined_reason": payload.get("undefined_reason"),
            "window": window,
        }
        self._observed_records.append(structured)

        if status != "computed" or not self._is_finite_number(raw_value):
            return

        exact_key = (
            record.get("operation_id"),
            record.get("procedure_id"),
            stage_id,
            record.get("iteration"),
            record.get("fold"),
            record.get("seed"),
            population,
            window,
            epoch,
            step,
            metric_name,
        )
        if not self._mark_seen(self._seen_exact, exact_key):
            return

        # Only mark an epoch-level observation as seen when window is epoch-level (not step)!
        # A step-window observation (window="step") must NEVER suppress a subsequent
        # EPOCH_COMPLETED full-epoch evaluation for the same metric.
        if window in {None, "epoch"}:
            epoch_key = (
                record.get("operation_id"),
                record.get("procedure_id"),
                stage_id,
                record.get("iteration"),
                record.get("fold"),
                record.get("seed"),
                population,
                epoch,
                metric_name,
            )
            self._mark_seen(self._seen_epoch_metrics, epoch_key)

        progress_step = step if step is not None else epoch
        self._emit_scalar(
            metric_name,
            float(raw_value),
            progress_step=progress_step,
            population=population,
            stage_id=stage_id,
            window=window,
        )

    def _handle_summary_event(
        self,
        record: Mapping[str, Any],
        payload: Mapping[str, Any],
        *,
        epoch: int | None,
        step: int | None,
        population: str | None,
        stage_id: str | None,
    ) -> None:
        scalars: dict[str, float] = {}
        for container_key in ("metrics", "scalars"):
            container = payload.get(container_key)
            if isinstance(container, Mapping):
                for key, value in container.items():
                    if self._is_finite_number(value):
                        scalars[str(key)] = float(value)
        for key in ("train_loss", "val_loss", "loss"):
            if key in payload and self._is_finite_number(payload[key]):
                scalars[key] = float(payload[key])

        progress_step = step if step is not None else epoch
        for name, value in scalars.items():
            # Skip summary duplicate if already observed in this exact epoch/stage/population
            epoch_key = (
                record.get("operation_id"),
                record.get("procedure_id"),
                stage_id,
                record.get("iteration"),
                record.get("fold"),
                record.get("seed"),
                population,
                epoch,
                name,
            )
            if epoch_key in self._seen_epoch_metrics:
                continue
            self._mark_seen(self._seen_epoch_metrics, epoch_key)
            self._emit_scalar(
                name,
                value,
                progress_step=progress_step,
                population=population,
                stage_id=stage_id,
                window="epoch",
            )

    def _emit_scalar(
        self,
        metric_name: str,
        value: float,
        *,
        progress_step: int | None,
        population: str | None,
        stage_id: str | None,
        window: str | None,
    ) -> None:
        scoped_name = f"{stage_id}.{metric_name}" if stage_id else metric_name
        full_key = (
            f"{population}_{scoped_name}"
            if population and not scoped_name.startswith(f"{population}_")
            else scoped_name
        )
        series = self._observed_scalars.get(full_key)
        if series is None:
            if len(self._observed_scalars) >= self._max_series:
                self._observed_scalars.popitem(last=False)
            series = deque(maxlen=self._max_records)
            self._observed_scalars[full_key] = series
        series.append((progress_step, value))

        if self._work is not None:
            safe_step = (
                progress_step if isinstance(progress_step, int) and progress_step >= 0 else None
            )
            split = (
                population
                if (population and not scoped_name.startswith(f"{population}_"))
                else None
            )
            try:
                self._work.metrics.log(scoped_name, value, step=safe_step, split=split)
            except RuntimeError:
                pass

            for binding in self.objective_bindings:
                if binding.matches(
                    metric=metric_name, population=population, stage_id=stage_id, window=window
                ):
                    target = binding.target_name or binding.metric
                    if target != full_key:
                        try:
                            self._work.metrics.log(target, value, step=safe_step)
                        except RuntimeError:
                            pass

    def _mark_seen(self, store: OrderedDict[tuple[Any, ...], None], key: tuple[Any, ...]) -> bool:
        if key in store:
            return False
        store[key] = None
        if len(store) > self._max_seen:
            store.popitem(last=False)
        return True

    @staticmethod
    def _optional_int(value: Any) -> int | None:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        return None

    @staticmethod
    def _is_finite_number(value: Any) -> bool:
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        )


def adapt_managed_dataset(
    work_input: WorkInput | Mapping[str, Any],
    data: Any,
    *,
    population: str = "train",
    protocol: str = "inductive",
    sample_ids: tuple[Any, ...] = (),
    split_plan_identity: str | None = None,
    fold_index: int | None = None,
    repeat_index: int | None = None,
    permitted_operations: tuple[str, ...] = (),
) -> Any:
    """Wrap loaded data in ``lambdatrain.data.ManagedPopulation`` with exact Forge identity.

    Uses ``WorkInput.content_id`` or ``WorkInput.sha256`` (never display ``name``).
    Raises ``ValueError`` when no exact immutable content identity is present.
    """
    require_lambdatrain()
    data_mod = importlib.import_module("lambdatrain.data")

    content_id: str | None = None
    sha256: str | None = None
    logical_source: str | None = None
    if isinstance(work_input, Mapping):
        content_id = (
            str(work_input["content_id"])
            if work_input.get("content_id")
            else str(work_input["dataset_id"])
            if work_input.get("dataset_id")
            else str(work_input["content_hash"])
            if work_input.get("content_hash")
            else None
        )
        sha256 = str(work_input["sha256"]) if work_input.get("sha256") else None
        logical_source = (
            str(work_input["logical_source"]) if work_input.get("logical_source") else None
        )
    else:
        raw_cid = getattr(work_input, "content_id", None)
        raw_sha = getattr(work_input, "sha256", None)
        raw_src = getattr(work_input, "logical_source", None)
        content_id = str(raw_cid) if raw_cid else None
        sha256 = str(raw_sha) if raw_sha else None
        logical_source = str(raw_src) if raw_src else None

    formatted_sha = f"sha256:{sha256}" if sha256 and not sha256.startswith("sha256:") else sha256
    source_id = content_id or formatted_sha
    if not source_id:
        raise ValueError(
            "Managed dataset adaptation requires an exact immutable identity "
            "(WorkInput.content_id or WorkInput.sha256); display names are not valid identities."
        )

    parent_fps = tuple(
        fp
        for fp in (
            formatted_sha,
            f"logical:{logical_source}" if logical_source else None,
        )
        if fp and fp != source_id
    )

    provenance = data_mod.PopulationProvenance(
        population=population,
        sample_ids=sample_ids,
        source_id=source_id,
        split_plan_identity=split_plan_identity,
        fold_index=fold_index,
        repeat_index=repeat_index,
        parent_fingerprints=parent_fps,
        permitted_operations=permitted_operations,
        protocol=protocol,
    )
    return data_mod.ManagedPopulation(data, provenance)


def build_execution_context(
    work: Work | None = None,
    *,
    operation_id: str | None = None,
    accelerator: str = "auto",
    checkpoint_subdir: str = "lambdatrain",
    output_dir: str | Path | None = None,
    seed: int | None = None,
    metadata: Mapping[str, Any] | None = None,
    objective_bindings: Sequence[ObjectiveBinding] = (),
    telemetry_path: str | Path | None = None,
    on_checkpoint_published: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[Any, ForgeTelemetrySink, ForgeCancellationBridge]:
    """Construct a wired ``lambdatrain.core.ExecutionContext`` from a Forge ``Work``."""
    lt = require_lambdatrain()
    ckpt_mod = importlib.import_module("lambdatrain.checkpointing")

    work_resources = None
    resolved_seed = 0 if seed is None else int(seed)
    resolved_output_dir = Path(output_dir) if output_dir is not None else None
    resolved_telemetry_path = Path(telemetry_path) if telemetry_path is not None else None
    checkpoint_store = None
    resolved_op_id = operation_id or "lambdatrain-work"

    bound_grant: EffectiveResourceGrant | None = None
    if work is not None:
        try:
            work_resources = work.resources
            bound_grant = work.resource_grant
            if seed is None and work.seed is not None:
                resolved_seed = int(work.seed)
            if resolved_output_dir is None:
                resolved_output_dir = work.run_dir / "lambdatrain"
            if resolved_telemetry_path is None:
                resolved_telemetry_path = work.run_dir / "artifacts" / "learning_telemetry.jsonl"
            ckpt_root = work.checkpoints.path(checkpoint_subdir)
            ckpt_root.mkdir(parents=True, exist_ok=True)
            checkpoint_store = ckpt_mod.LocalCheckpointStore(ckpt_root)
            if operation_id is None:
                resolved_op_id = work.name
        except RuntimeError:
            pass

    if checkpoint_store is None and resolved_output_dir is not None:
        ckpt_root = resolved_output_dir / "checkpoints"
        ckpt_root.mkdir(parents=True, exist_ok=True)
        checkpoint_store = ckpt_mod.LocalCheckpointStore(ckpt_root)

    if bound_grant is not None:
        effective = restrict_effective_grant(bound_grant, accelerator=accelerator)
        grant = to_lambdatrain_resource_grant(effective)
    else:
        grant = build_resource_grant(work_resources, accelerator=accelerator)
    cancellation = ForgeCancellationBridge(work)
    telemetry = ForgeTelemetrySink(
        work,
        cancellation=cancellation,
        telemetry_path=resolved_telemetry_path,
        objective_bindings=objective_bindings,
        on_checkpoint_published=on_checkpoint_published,
    )
    context = lt.ExecutionContext(
        operation_id=resolved_op_id,
        resources=grant,
        output_dir=resolved_output_dir,
        cancellation=cancellation.token,
        telemetry=telemetry,
        checkpoint_store=checkpoint_store,
        seed=resolved_seed,
        metadata=dict(metadata or {}),
    )
    return context, telemetry, cancellation
