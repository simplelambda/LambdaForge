"""Owned, metadata-only evidence inspection shared by local and remote extensions."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def recovery_code_cohort(origin: Any, code: Any) -> str | None:
    """Label a non-origin code cohort without changing any native scientific ID."""
    from lambdaforge.reproducibility.ScientificIdentity import ScientificIdentity

    if code is None:
        return None
    if not isinstance(code, dict) or not code:
        raise ValueError("Historical Attempt code provenance is malformed.")
    identity = ScientificIdentity.from_payload(code).digest
    if isinstance(origin, dict) and identity == ScientificIdentity.from_payload(origin).digest:
        return None
    return "code-" + identity.removeprefix("sha256:")


def _approved_recovery_codes(
    root: Path, origin: dict[str, Any]
) -> dict[str | None, dict[str, dict[str, Any]]]:
    """Read the native recovery audit, including later retries of the same approved code."""
    import json
    import stat

    from lambdaforge.reproducibility.ScientificIdentity import ScientificIdentity

    history = root / "recovery-history.jsonl"
    if history.resolve() != history:
        raise ValueError("Unsafe extension recovery code history.")
    if not history.exists():
        return {}
    info = history.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > 64 * 1024**2:
        raise ValueError("Unsafe or oversized extension recovery code history.")
    current = ScientificIdentity.from_payload(origin).digest
    approved: dict[str | None, dict[str, dict[str, Any]]] = {}
    with history.open("rb") as stream:
        while line := stream.readline(1024**2 + 1):
            if len(line) > 1024**2:
                raise ValueError("Extension recovery code record exceeds its metadata bound.")
            if not line.strip():
                continue
            entry = json.loads(line)
            if (
                not isinstance(entry, dict)
                or not isinstance(entry.get("code_identity"), dict)
                or not entry["code_identity"]
                or entry.get("compatible_evidence_reuse") is not True
                or entry.get("job_id") is not None and not isinstance(entry["job_id"], str)
            ):
                raise ValueError("Invalid native recovery code attestation.")
            identity = ScientificIdentity.from_payload(entry["code_identity"]).digest
            if identity != current and entry.get("accept_code_change") is not True:
                raise ValueError("Recovery code changed without a native approval.")
            current = identity
            approved.setdefault(entry.get("job_id"), {})[identity] = entry["code_identity"]
    return approved


def read_extension_configuration(directory: Path) -> dict[str, Any]:
    """Preserve frozen authoring order without reading the researcher's edited YAML.

    Atomic JSON sorts mapping keys, but authored dimension order determines native Trial
    ordinals. Use the Execution-owned snapshot only if its exact JSON values equal the
    frozen configuration. The caller must still verify the original scientific fingerprint
    and authoritative Attempts. Missing order evidence never waives those checks.
    """
    import json
    from collections.abc import Mapping

    import yaml

    from lambdaforge.work.recovery import read_owned_json

    raw = read_owned_json(directory / "configuration.json")
    snapshot = directory / "authored.yaml"
    if not snapshot.exists() and not snapshot.is_symlink():
        return raw
    if (
        snapshot.is_symlink() or snapshot.resolve() != snapshot
        or not snapshot.is_file() or snapshot.stat().st_size > 1024 * 1024
    ):
        raise ValueError("Original Study authoring snapshot is unsafe or oversized.")
    try:
        authored = yaml.safe_load(snapshot.read_text(encoding="utf-8"))
        if not isinstance(authored, Mapping) or json.dumps(
            authored, sort_keys=True, allow_nan=False
        ) != json.dumps(raw, sort_keys=True, allow_nan=False):
            raise ValueError("Original Study authoring snapshot differs from frozen configuration.")
    except (yaml.YAMLError, UnicodeError, TypeError) as error:
        raise ValueError("Original Study authoring snapshot is corrupt.") from error
    return dict(authored)


def inspect_extension_execution(
    directory: str, job_id: str | None = None, *, allow_partial: bool = False,
    original_directory: str | None = None,
) -> dict[str, Any]:
    """Validate native fixed evidence on its host, without copying artifact bytes.

    This function is also shipped as source to an existing scientific interpreter. Keep
    imports inside it: historical environments need not contain the extension service.
    """
    import hashlib
    import json
    from collections.abc import Mapping

    from lambdaforge.analysis.Evidence import normalize_evidence
    from lambdaforge.reproducibility.ScientificIdentity import ScientificIdentity
    from lambdaforge.runtime.CrossProcessFileLock import CrossProcessFileLock
    from lambdaforge.work.config import WorkConfig
    from lambdaforge.work.recovery import (
        fixed_inventory,
        read_owned_json,
        restore_seed_context,
        validate_execution,
        validate_recovery_configuration,
    )
    from lambdaforge.work.runner import _identity_values, _resolve_inputs, _validate_fixed_recovery

    root = Path(directory)
    with CrossProcessFileLock(
        root / ".controller.lock",
        shared=True,
        create=False,
        timeout_seconds=0.1,
        poll_interval_seconds=0.01,
    ):
        original = Path(original_directory) if original_directory is not None else None
        relocation = {"original_path": original} if original is not None else {}
        manifest = validate_execution(root, **relocation)
        if manifest.get("job_id") != job_id:
            raise ValueError("Execution does not belong to its recorded native Job.")
        source = Path(str(manifest["source"]))
        if original is not None:
            from lambdaforge.work.staged_input_identity import archived_configuration_source

            source = archived_configuration_source(source, root, original)
        raw = read_extension_configuration(root)
        config = restore_seed_context(WorkConfig.from_mapping(raw, source=source), manifest)
        if len(config.levels) != 1 or len(config.levels[0].runs) != 1:
            raise ValueError("Extension requires one native fixed Work.")
        definition = config.levels[0].runs[0]
        if definition.objective is None:
            raise ValueError("Extension requires an explicit scientific objective.")
        design = definition.study_design
        if design is None or design.kind != "sweep" or design.replication != "fixed":
            raise ValueError("Extension requires a fixed explicit-seed sweep.")
        validate_recovery_configuration(config, manifest)
        if original is None:
            _validate_fixed_recovery(definition, source, root, manifest)
            inventory = fixed_inventory(root, manifest=manifest)
        else:
            _validate_fixed_recovery(definition, source, root, manifest, original_path=original)
            inventory = fixed_inventory(root, manifest=manifest, original_path=original)
        aggregate = read_owned_json(root / "result.json")
        complete = aggregate.get("status") == "succeeded"
        if not complete and (
            not allow_partial or aggregate.get("status") not in {"failed", "cancelled", "timeout"}
        ):
            raise ValueError("Complete required evidence with native retry before extending.")
        attested = {(run["run_id"], run["attempt_id"]): run for run in aggregate["runs"]}
        origin_code = manifest["code_identity"]
        approved = None
        expected = {}

        def fingerprint(payload: dict[str, Any], code: Mapping[str, Any]) -> str:
            return ScientificIdentity.from_payload({**payload, "code": code}).digest

        for trial, variant in enumerate(definition.variants, 1):
            _, inputs, normalized = _resolve_inputs(
                {**definition.parameters, **variant}, source.parent
            )
            input_ids = [value.identity_dict() for value in inputs.values()]
            for seed in definition.seeds:
                expected[trial, seed] = {
                    "identity_version": 1,
                    "work_class": definition.work_class,
                    "parameters": normalized,
                    "inputs": input_ids,
                    "seed": seed,
                    "trial_parameters": dict(variant),
                }
        evidence = []
        environments = []
        for key, run in inventory["latest"].items():
            if not complete and (run.get("status") != "succeeded" or run.get("pruned")):
                continue  # Extension never schedules missing/failed cells of the origin.
            if (
                run.get("status") != "succeeded"
                or run.get("pruned")
                or key not in expected
            ):
                raise ValueError(
                    "Required historical Run is incomplete or incompatible; use native retry."
                )
            saved = attested.get((run["run_id"], run["attempt_id"]))
            fields = (
                "status",
                "scientific_fingerprint",
                "job_id",
                "metrics",
                "parameters",
                "inputs",
                "seed_metadata",
                "objective_observation",
            )
            if not isinstance(saved, Mapping) or any(saved.get(f) != run.get(f) for f in fields):
                raise ValueError("Aggregate and authoritative Attempt evidence disagree.")
            if "code_identity" in saved and saved["code_identity"] != run.get("code_identity"):
                raise ValueError("Aggregate code provenance differs from the Attempt.")
            trial = run["trial"]
            payload = expected[key]
            recorded = run.get("scientific_fingerprint")
            if (
                json.dumps(trial.get("parameters"), sort_keys=True, allow_nan=False)
                != json.dumps(payload["trial_parameters"], sort_keys=True, allow_nan=False)
                or trial != saved.get("trial")
            ):
                raise ValueError("Historical Attempt parameters differ from its cell.")

            if "code_identity" in run:
                code = run["code_identity"]
                if not isinstance(code, Mapping) or not code:
                    raise ValueError("Historical Attempt code provenance is malformed.")
            elif recorded == fingerprint(payload, origin_code):
                code = origin_code
            else:
                # Legacy Attempt envelopes carry a fingerprint and Job ID, but not the
                # code identity. Only that Job's native audited revisions may explain it.
                if approved is None:
                    approved = _approved_recovery_codes(root, origin_code)
                revisions = approved.get(run.get("job_id"), {})
                matching = [
                    candidate for candidate in revisions.values()
                    if recorded == fingerprint(payload, candidate)
                ]
                if len(matching) != 1:
                    raise ValueError(
                        "Historical Attempt fingerprint differs from its cell or "
                        "lacks an approved native recovery."
                    )
                code = matching[0]
            cohort = recovery_code_cohort(origin_code, code)
            if cohort is not None:
                if approved is None:
                    approved = _approved_recovery_codes(root, origin_code)
                identity = ScientificIdentity.from_payload(code).digest
                if identity not in approved.get(run.get("job_id"), {}):
                    raise ValueError("Historical Attempt code lacks an approved native recovery.")
            if recorded != fingerprint(payload, code):
                raise ValueError("Historical Attempt scientific fingerprint differs from its cell.")
            _, observations = normalize_evidence({"runs": [run]}, definition.objective)
            if not observations or observations[0].get("final_objective") is None:
                raise ValueError("Historical Run lacks the declared final objective evidence.")
            recorded_dir = Path(run["run_dir"])
            physical_dir = root / recorded_dir.relative_to(original) if original else recorded_dir
            result = physical_dir / "result.json"
            relative = Path(str(run.get("environment_manifest", "environment.json")))
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Unsafe historical environment reference.")
            env_path = physical_dir / relative
            if env_path.stat().st_size > 256 * 1024:
                raise ValueError("Environment metadata is oversized.")
            environments.append(read_owned_json(env_path))
            # Only scalars and provenance are transferred; not histories, artifact manifests,
            # result payloads, models or checkpoints. Original Attempt remains authoritative.
            evidence.append(
                {
                    **{f: run.get(f) for f in fields},
                    "code_identity": code,
                    "attempt_job_id": run.get("job_id"),
                    **({"recovery_code_cohort": cohort} if cohort is not None else {}),
                    "execution_id": run["execution_id"],
                    "run_id": run["run_id"],
                    "attempt_id": run["attempt_id"],
                    "seed": run["seed"],
                    "trial": run["trial"],
                    "duration_seconds": run.get("duration_seconds"),
                    "result_path": str(recorded_dir / "result.json"),
                    "result_sha256": hashlib.sha256(result.read_bytes()).hexdigest(),
                }
            )
        if not evidence or complete and len(evidence) != len(expected):
            raise ValueError("Required fixed Study evidence is incomplete; use native retry.")
        # Serializing here also rejects non-finite/corrupt metadata before paging it.
        value = {
            "manifest": manifest,
            "configuration": raw,
            # Wire paging canonicalizes JSON keys too. This string preserves authored order
            # across the metadata transport; its values still match configuration exactly.
            "configuration_ordered_json": json.dumps(raw, allow_nan=False),
            "analysis_semantics": read_owned_json(root / "analysis-semantics.json").get(
                definition.name, {}
            ),
            "execution_dir": str(original or root),
            "manifest_sha256": hashlib.sha256((root / "execution.json").read_bytes()).hexdigest(),
            "fixed_identities": _identity_values(definition.parameters, source.parent),
            "evidence": evidence,
            "environments": environments,
            "spent_runs": inventory["spent_runs"],
            "elapsed_seconds": inventory["elapsed_seconds"],
        }
        value["environments"] = [
            json.loads(item)
            for item in sorted(
                {
                    json.dumps(
                        {
                            key: env.get(key)
                            for key in (
                                "lambdaforge_version",
                                "python",
                                "platform",
                                "packages",
                                "torch",
                                "plugins",
                                "external_tools",
                            )
                        },
                        sort_keys=True,
                        allow_nan=False,
                    )
                    for env in environments
                }
            )
        ]
        return json.loads(json.dumps(value, allow_nan=False))
