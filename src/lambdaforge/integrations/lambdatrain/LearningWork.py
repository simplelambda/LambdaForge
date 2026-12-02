"""Official LambdaForge Work executing managed learning through LambdaTrain."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from typing import Any

from lambdaforge.integrations.lambdatrain.bridge import (
    ObjectiveBinding,
    build_execution_context,
    require_lambdatrain,
)
from lambdaforge.work.Work import Work

_NON_SUCCESS_STOP_REASONS = frozenset({"cancelled", "external_stop", "interrupted", "failed"})


class LambdaTrainWork(Work):
    """Official learning Work executing ``LambdaTrain`` inside Forge's single Work lifecycle.

    Supports both:
    - Declarative or programmatic single-fit learning via ``Trainer.fit(...)``.
    - Multi-stage scientific workflows via ``LearningProcedure.run(...)``.

    Honors Forge resource grants, cooperative cancellation, incremental telemetry
    streaming, committed checkpoint registration, and complete model artifact
    publication without silently suppressing failures.
    """

    def build_model(self, model_spec: Any, **parameters: Any) -> Any:
        """Resolve a model from an instance, callable, or LambdaModels spec mapping."""
        del parameters
        if model_spec is None:
            return None
        if isinstance(model_spec, Mapping) and "type" in model_spec:
            from lambdaforge.integrations.lambdamodels import catalog as lm_catalog

            return lm_catalog.build_component(model_spec)
        if callable(model_spec) and not hasattr(model_spec, "parameters"):
            return model_spec()
        return model_spec

    def build_data(self, **parameters: Any) -> Any:
        """Return a ``DataBundle`` or mapping with ``train``/``val``/``test`` populations."""
        return parameters.get("data")

    def build_objective(self, objective_spec: Any, **parameters: Any) -> Any:
        """Resolve an objective through LambdaTrain's public declarative builder."""
        del parameters
        if objective_spec is None:
            return None
        if isinstance(objective_spec, Mapping):
            cfg_mod = importlib.import_module("lambdatrain.config")
            return cfg_mod.build_objective_from_mapping(dict(objective_spec))
        return objective_spec

    def build_metrics(self, metrics_spec: Any, **parameters: Any) -> tuple[Any, ...]:
        """Resolve metric specs through LambdaTrain's public declarative builder."""
        del parameters
        if not metrics_spec:
            return ()
        cfg_mod = importlib.import_module("lambdatrain.config")
        items = (
            list(metrics_spec.values())
            if isinstance(metrics_spec, Mapping)
            else list(metrics_spec)
            if isinstance(metrics_spec, Sequence) and not isinstance(metrics_spec, (str, bytes))
            else [metrics_spec]
        )
        resolved = []
        for item in items:
            if isinstance(item, Mapping):
                resolved.append(cfg_mod.build_metric_spec_from_mapping(dict(item)))
            else:
                resolved.append(item)
        return tuple(resolved)

    def build_procedure(self, procedure_spec: Any, **parameters: Any) -> Any:
        """Resolve a ``LearningProcedure`` from an instance or declarative mapping."""
        if procedure_spec is None:
            return None
        if isinstance(procedure_spec, Mapping):
            cfg_mod = importlib.import_module("lambdatrain.config")
            callables = parameters.get("callables")
            return cfg_mod.build_procedure_from_mapping(dict(procedure_spec), callables=callables)
        return procedure_spec

    def run(
        self,
        *,
        trainer: Mapping[str, Any] | Any = None,
        model: Any = None,
        objective: Any = None,
        loss: Any = None,
        metrics: Any = None,
        data: Any = None,
        train_data: Any = None,
        val_data: Any = None,
        procedure: Any = None,
        initial_artifacts: Mapping[str, Any] | None = None,
        allowed_populations: Sequence[str] | None = None,
        callables: Mapping[str, Any] | None = None,
        accelerator: str = "auto",
        resume_from: str | None = None,
        resume: bool = False,
        allow_fresh_restart: bool = False,
        save_model: bool = False,
        objective_bindings: Sequence[ObjectiveBinding | Mapping[str, Any]] = (),
        **extra: Any,
    ) -> dict[str, Any]:
        """Execute managed learning through LambdaTrain and publish structured evidence."""
        lt = require_lambdatrain()
        parsed_bindings = tuple(
            item
            if isinstance(item, ObjectiveBinding)
            else ObjectiveBinding(
                metric=str(item["metric"]),
                target_name=str(item["target_name"]) if item.get("target_name") else None,
                population=str(item["population"]) if item.get("population") else None,
                stage_id=str(item["stage_id"]) if item.get("stage_id") else None,
            )
            for item in objective_bindings
        )
        published_generations: list[dict[str, Any]] = []

        def _on_checkpoint_published(entry: dict[str, Any]) -> None:
            """Incrementally register committed checkpoint generations as they occur."""
            published_generations.append(dict(entry))
            if self._runtime is None:
                return
            ckpt_id = entry.get("checkpoint_id")
            kind = entry.get("kind")
            latest_id = ckpt_id if kind != "best" else None
            best_id = ckpt_id if kind == "best" else None
            existing: dict[str, Any] = (
                dict(self.checkpoints.load_json("lambdatrain_checkpoints.json"))
                if self.checkpoints.exists("lambdatrain_checkpoints.json")
                else {}
            )
            self.checkpoints.save_json(
                "lambdatrain_checkpoints.json",
                {
                    "latest_checkpoint_id": latest_id or existing.get("latest_checkpoint_id"),
                    "best_checkpoint_id": best_id or existing.get("best_checkpoint_id"),
                    "recovery_boundary": existing.get("recovery_boundary") or "epoch",
                    "published": list(published_generations[-256:]),
                },
                step=entry.get("epoch") or entry.get("step"),
            )

        context, telemetry, cancellation = build_execution_context(
            self,
            accelerator=accelerator,
            metadata={"work_class": f"{type(self).__module__}.{type(self).__qualname__}"},
            objective_bindings=parsed_bindings,
            on_checkpoint_published=_on_checkpoint_published,
        )
        cancellation.sync()

        # Mode 1: Multi-stage LearningProcedure
        resolved_procedure = self.build_procedure(procedure, callables=callables, **extra)
        if resolved_procedure is not None:
            result = resolved_procedure.run(
                initial_artifacts=initial_artifacts,
                allowed_populations=allowed_populations,
                context=context,
                resume=bool(resume or self._is_resuming()),
            )
            cancellation.sync()
            summary = self._summarize_procedure_result(result, telemetry)
            self._register_committed_checkpoints(summary, telemetry)
            self._publish_summary(summary, telemetry)
            return summary

        # Mode 2: Standard Trainer.fit
        resolved_model = self.build_model(model, **extra)
        if resolved_model is None:
            raise ValueError("LambdaTrainWork requires either 'procedure' or 'model'.")
        resolved_data = data if data is not None else self.build_data(**extra)
        resolved_objective = self.build_objective(objective, **extra)
        resolved_metrics = self.build_metrics(metrics, **extra)

        trainer_cfg = (
            lt.TrainerConfig.from_mapping(dict(trainer))
            if isinstance(trainer, Mapping)
            else trainer
        )
        trainer_cls = importlib.import_module("lambdatrain.trainers").Trainer
        engine = trainer_cls(trainer_cfg)

        effective_resume_from = resume_from or self._resolve_compatible_resume_checkpoint(
            context,
            require_resume=bool(resume or self._is_resuming()) and not allow_fresh_restart,
        )
        fit_kwargs: dict[str, Any] = {
            "model": resolved_model,
            "context": context,
        }
        if isinstance(resolved_data, Mapping):
            if train_data is None and resolved_data.get("train") is not None:
                train_data = resolved_data["train"]
            if val_data is None and resolved_data.get("val") is not None:
                val_data = resolved_data["val"]
        elif resolved_data is not None:
            fit_kwargs["data"] = resolved_data
        if train_data is not None:
            fit_kwargs["train_data"] = train_data
        if val_data is not None:
            fit_kwargs["val_data"] = val_data
        if resolved_objective is not None:
            fit_kwargs["objective"] = resolved_objective
        if loss is not None:
            fit_kwargs["loss"] = loss
        if resolved_metrics:
            fit_kwargs["metrics"] = resolved_metrics
        if effective_resume_from is not None:
            fit_kwargs["resume_from"] = effective_resume_from

        training_result = engine.fit(**fit_kwargs)
        cancellation.sync()

        summary = self._summarize_training_result(training_result, telemetry)
        self._register_committed_checkpoints(summary, telemetry)
        stop_reason = str(summary.get("stop_reason") or "").lower()
        if stop_reason in _NON_SUCCESS_STOP_REASONS or cancellation.token.is_cancelled:
            self._publish_summary(summary, telemetry)
            raise RuntimeError(
                "LambdaTrainWork stopped before completion "
                f"(stop_reason={stop_reason or 'cancelled'})."
            )
        if save_model:
            self._save_model_artifact(training_result.model, summary)
        self._publish_summary(summary, telemetry)
        return summary

    def _is_resuming(self) -> bool:
        try:
            return bool(self.resuming)
        except RuntimeError:
            return False

    def _resolve_compatible_resume_checkpoint(
        self, context: Any, *, require_resume: bool = False
    ) -> str | None:
        """Resolve latest committed checkpoint; fail explicitly if required recovery is missing."""
        if not require_resume:
            return None
        store = getattr(context, "checkpoint_store", None)
        if store is None:
            raise RuntimeError(
                "Required learning recovery failed: no checkpoint_store bound to ExecutionContext."
            )
        if self._runtime is None:
            raise RuntimeError(
                "Required learning recovery failed: Work is not bound to a WorkRuntime."
            )
        if not self.checkpoints.exists("lambdatrain_checkpoints.json"):
            raise RuntimeError(
                "Required learning recovery failed: committed checkpoint receipt "
                "'lambdatrain_checkpoints.json' is missing; refusing to start a fresh fit."
            )
        receipt = self.checkpoints.load_json("lambdatrain_checkpoints.json")
        latest = receipt.get("latest_checkpoint_id") if isinstance(receipt, Mapping) else None
        if not latest or not store.exists(str(latest)):
            raise RuntimeError(
                f"Required learning recovery failed: checkpoint generation {latest!r} is missing "
                "or unavailable in checkpoint_store; refusing to start a fresh fit."
            )
        return str(latest)

    def _register_committed_checkpoints(self, summary: dict[str, Any], telemetry: Any) -> None:
        """Persist committed LambdaTrain checkpoint references via Forge CheckpointCollection."""
        if self._runtime is None:
            return
        latest = summary.get("latest_checkpoint_id")
        best = summary.get("best_checkpoint_id")
        published = list(getattr(telemetry, "published_checkpoints", ()))
        if not (latest or best or published):
            return
        self.checkpoints.save_json(
            "lambdatrain_checkpoints.json",
            {
                "latest_checkpoint_id": latest,
                "best_checkpoint_id": best,
                "recovery_boundary": summary.get("recovery_boundary"),
                "published": published,
            },
            step=summary.get("completed_epochs"),
        )

    def _save_model_artifact(self, model: Any, summary: dict[str, Any]) -> None:
        """Publish the complete model artifact directory via LambdaModels; never fail silently."""
        from lambdaforge.integrations.lambdamodels import catalog as lm_catalog

        lm_catalog.require_lambdamodels()
        try:
            out_dir = self.run_dir / "artifacts" / "trained_model"
        except RuntimeError as error:
            raise RuntimeError(
                "save_model=True requires a bound Work runtime with an owned run_dir."
            ) from error
        lm_catalog.save_model_artifact(model, out_dir, mode="weights_only", overwrite=True)
        self.outputs.artifact("trained_model", out_dir, role="model")
        summary["model_artifact_name"] = "trained_model"

    def _publish_summary(self, summary: dict[str, Any], telemetry: Any) -> None:
        try:
            self.outputs.value("learning_summary", summary)
            tpath = getattr(telemetry, "telemetry_path", None)
            if tpath is not None and tpath.exists():
                self.outputs.artifact("learning_telemetry", tpath, role="telemetry")
        except RuntimeError:
            pass

    @staticmethod
    def _summarize_training_result(result: Any, telemetry: Any) -> dict[str, Any]:
        stop_reason = getattr(result.stop_reason, "value", str(result.stop_reason))
        status = (
            "cancelled"
            if stop_reason == "external_stop"
            else "interrupted"
            if stop_reason == "interrupted"
            else "failed"
            if stop_reason == "failed"
            else "completed"
        )
        return {
            "mode": "trainer",
            "status": status,
            "completed_cleanly": stop_reason not in _NON_SUCCESS_STOP_REASONS,
            "backend": getattr(result.backend, "value", str(result.backend)),
            "stop_reason": stop_reason,
            "completed_epochs": int(result.completed_epochs),
            "completed_steps": int(result.completed_steps),
            "final_scalars": {
                str(k): float(v)
                for k, v in (result.final_scalars or {}).items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            },
            "best_checkpoint_id": result.best_checkpoint_id,
            "latest_checkpoint_id": result.latest_checkpoint_id,
            "best_monitor_value": result.best_monitor_value,
            "best_monitor_epoch": result.best_monitor_epoch,
            "recovery_boundary": getattr(
                result.recovery_boundary, "value", str(result.recovery_boundary)
            ),
            "telemetry_event_count": int(getattr(telemetry, "event_count", 0)),
        }

    @staticmethod
    def _summarize_procedure_result(result: Any, telemetry: Any) -> dict[str, Any]:
        stop_reason = getattr(result.stop_reason, "value", str(result.stop_reason))
        stages = []
        for stage in result.stage_results:
            stages.append(
                {
                    "stage_id": stage.stage_id,
                    "stage_type": stage.stage_type,
                    "status": getattr(stage.status, "value", str(stage.status)),
                    "population": stage.population,
                    "checkpoint_id": stage.checkpoint_id,
                    "metrics": {
                        str(k): float(v)
                        for k, v in (stage.metrics or {}).items()
                        if isinstance(v, (int, float)) and not isinstance(v, bool)
                    },
                }
            )
        return {
            "mode": "procedure",
            "procedure_id": result.procedure_id,
            "status": str(result.status),
            "completed_cleanly": stop_reason not in _NON_SUCCESS_STOP_REASONS
            and str(result.status) == "completed",
            "stop_reason": stop_reason,
            "stages": stages,
            "telemetry_event_count": int(getattr(telemetry, "event_count", 0)),
        }


__all__ = ["LambdaTrainWork"]
