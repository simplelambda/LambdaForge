"""Verify and index a portable Study series without adopting executable ownership."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from lambdaforge.products.registry import ProductRegistry
from lambdaforge.reproducibility.ScientificIdentity import ScientificIdentity
from lambdaforge.runtime.CrossProcessFileLock import CrossProcessFileLock
from lambdaforge.work.extension_design import candidate_id, cell_id
from lambdaforge.work.extension_evidence import _approved_recovery_codes, recovery_code_cohort
from lambdaforge.work.models import atomic_json
from lambdaforge.work.StudyImport import StudyImport, _mapping, _relative


def index_path(root: Path, series: str) -> Path:
    if not re.fullmatch(r"series-[0-9a-f]{24}", series):
        raise ValueError("An exact imported Study series ID is required.")
    path = root / ".imported-study-series" / f"{series}.json"
    if path.resolve() != path:
        raise ValueError("Imported Study series index cannot contain symbolic paths.")
    return path


def import_series(
    source: Path, root: Path, registry: ProductRegistry, *, apply: bool
) -> dict[str, Any]:
    """Verify every package before publication; one immutable logical index, no fake Job."""
    if source.resolve() != source or source.is_relative_to(root) or root.is_relative_to(source):
        raise ValueError("Study series package must be non-symbolic and outside the result store.")
    collection = _mapping(source / "collection.json")
    if (
        collection.get("study_series_export_version") != 2
        or collection.get("read_only") is not True
    ):
        raise ValueError("A native version-2 read-only Study series export is required.")
    series = str(collection.get("study_series_id", ""))
    destination = index_path(root, series)
    view_path = source / "series-view.json"
    view = _mapping(view_path)
    if hashlib.sha256(view_path.read_bytes()).hexdigest() != collection.get("view_sha256"):
        raise ValueError("Study series view hash differs from its export manifest.")
    journal = _mapping(source / "series.json")
    checksum = journal.pop("checksum", None)
    if (
        checksum != ScientificIdentity.from_payload(journal).digest
        or journal.get("study_series_id") != series
    ):
        raise ValueError("Study series export journal checksum or identity differs.")
    revisions = journal.get("revisions")
    if not isinstance(revisions, list) or not revisions:
        raise ValueError("Study series export lacks its reviewed design revisions.")
    required = revisions[-1].get("required_cells")
    if not isinstance(required, list) or not all(isinstance(row, dict) for row in required):
        raise ValueError("Study series export lacks its reviewed design cells.")
    if view.get("objective") != revisions[-1]["configuration"].get("objective"):
        raise ValueError("Study series objective differs from its reviewed design.")
    rows = collection.get("executions")
    if not isinstance(rows, list) or len(rows) != len(revisions) or not 1 <= len(rows) <= 1024:
        raise ValueError("Study series package inventory is missing or oversized.")
    packages = []
    completed: dict[str, tuple[int, dict[str, Any]]] = {}
    seen_executions: set[str] = set()
    sealed = {
        (run["execution_id"], run["run_id"], run["attempt_id"]): run
        for owner in (revisions[0], *journal.get("operations", []))
        for run in owner.get("evidence", [])
        if run.get("recovery_code_cohort")
    }
    for revision, row in enumerate(rows):
        if not isinstance(row, dict) or row.get("revision") != revision:
            raise ValueError("Study series package revision order differs.")
        reference = row["package"]
        if revision and reference.get("no_execution_package") is True:
            continue
        path = source / _relative(reference["manifest"])
        if path.name != "manifest.json" or not path.is_relative_to(source / f"revision-{revision}"):
            raise ValueError("Study series package escaped its revision.")
        plan = StudyImport.inspect(path.parent, root, registry)
        if plan["execution_id"] in seen_executions:
            raise ValueError("Duplicate native Execution in Study series.")
        seen_executions.add(plan["execution_id"])
        packages.append((path.parent, plan))
        if not plan["finalized"]:
            continue  # Snapshot Attempts are not sealed scientific evidence.
        execution = path.parent / "execution"
        result = _mapping(execution / "result.json", verified_aggregate=True)
        origin_code = _mapping(execution / "execution.json").get("code_identity")
        approved = None
        for run in result["runs"]:
            if run["status"] != "succeeded" or run.get("pruned"):
                continue
            key = cell_id(candidate_id(run["trial"]["parameters"]), run["seed"])
            if key in completed:
                raise ValueError("Duplicate completed scientific cell across imported revisions.")
            reference = sealed.get((run["execution_id"], run["run_id"], run["attempt_id"]))
            code = run.get("code_identity")
            if reference is not None:
                # Legacy native Attempt envelopes do not include code_identity. The
                # checksummed series journal preserves the validated native audit binding.
                if (
                    reference["scientific_fingerprint"] != run["scientific_fingerprint"]
                    or reference["attempt_job_id"] != run.get("job_id")
                    or (code is not None and code != reference["code_identity"])
                ):
                    raise ValueError("Study series recovery provenance differs from its Attempt.")
                code = reference["code_identity"]
            cohort = recovery_code_cohort(origin_code, code)
            if reference is not None and cohort != reference["recovery_code_cohort"]:
                raise ValueError("Study series recovery code cohort differs from its Attempt.")
            if cohort is not None:
                if not isinstance(origin_code, dict):
                    raise ValueError("Portable recovery is missing its original code identity.")
                if approved is None:
                    approved = _approved_recovery_codes(execution, origin_code)
                identity = ScientificIdentity.from_payload(code).digest
                if identity not in approved.get(run.get("job_id"), {}):
                    raise ValueError("Portable code cohort lacks an approved native recovery.")
            completed[key] = (
                revision,
                {**run, "code_identity": code, "recovery_code_cohort": cohort},
            )
    cells = view.get("cells")
    if not isinstance(cells, list) or not cells:
        raise ValueError("Study series export has no declared evidence cells.")
    seen: set[str] = set()
    accepted: set[str] = set()
    runs = []
    for cell in cells:
        candidate = candidate_id(cell["parameters"])
        key = cell_id(candidate, cell["seed"])
        if (
            cell["candidate_id"] != candidate
            or cell["cell_id"] != key
            or key in seen
            or type(cell["seed"]) is not int
            or type(cell["presentation_trial"]) is not int
            or cell["presentation_trial"] < 1
            or type(cell["origin_revision"]) is not int
            or not 0 <= cell["origin_revision"] < len(rows)
        ):
            raise ValueError("Invalid or duplicate scientific cell in portable Study series.")
        seen.add(key)
        if cell["status"] == "succeeded":
            native = completed.get(key)
            if (
                native is None
                or native[0] != cell["origin_revision"]
                or any(
                    cell[field] != native[1][field]
                    for field in ("execution_id", "run_id", "attempt_id")
                )
            ):
                raise ValueError("Study series cell differs from its verified native Attempt.")
            accepted.add(key)
            projected = {**cell, "metrics": native[1]["metrics"]}
            if cohort := native[1]["recovery_code_cohort"]:
                projected.update(
                    code_identity=native[1]["code_identity"],
                    attempt_job_id=native[1].get("job_id"),
                    recovery_code_cohort=cohort,
                )
            runs.append(projected)
        else:
            if cell["status"] not in {"pending", "incomplete"} or any(
                cell.get(field) is not None for field in ("execution_id", "run_id", "attempt_id")
            ):
                raise ValueError("Unsealed Study series cell claims native result ownership.")
            runs.append({**cell, "metrics": {}})
    if not completed.keys() <= seen:
        raise ValueError("A native package contains completed cells outside the series design.")
    if {(item["cell_id"], item["proposed_trial"]) for item in required} != {
        (run["cell_id"], run["presentation_trial"]) for run in runs
    }:
        raise ValueError("Portable Study cells differ from the reviewed series design.")
    state = collection.get("state")
    if (state == "succeeded") != (len(accepted) == len(seen)):
        raise ValueError("Study series completion differs from its verified evidence.")
    mixed_code = any(
        row.get("code_compatibility", {}).get("kind") == "revisioned-current"
        for row in revisions
    ) or any(run.get("recovery_code_cohort") for run in runs)
    for run in runs:
        cohort = f"revision-{run['origin_revision']}"
        run["code_cohort"] = (
            f"{cohort}-{run['recovery_code_cohort']}" if run.get("recovery_code_cohort")
            else (cohort if mixed_code else "compatible-series")
        )
    index = {
        "study_series_import_version": 1,
        "study_series_id": series,
        "name": view["name"],
        "status": state,
        "state": state,
        "objective": view["objective"],
        "mixed_code": mixed_code,
        "counts": {
            "completed": len(accepted),
            "required": len(seen),
            "pending": len(seen) - len(accepted),
            "candidates": len({run["candidate_id"] for run in runs}),
        },
        "runs": runs,
        "packages": [
            {key: plan[key] for key in ("name", "execution_id", "package_id")}
            for _, plan in packages
        ],
        "imported": True,
        "read_only": True,
    }
    if destination.exists() and _mapping(destination) != index:
        raise ValueError("An incompatible snapshot of this imported series is already registered.")
    if apply:
        with CrossProcessFileLock(
            destination.parent / f".{series}.lock",
            shared=False,
            timeout_seconds=30,
            poll_interval_seconds=0.02,
        ):
            if destination.exists() and _mapping(destination) != index:
                raise ValueError("Imported series changed before publication.")
            for package, plan in packages:
                receipt = StudyImport.inspect(package, root, registry, apply=True)
                if receipt["package_id"] != plan["package_id"]:
                    raise ValueError("A native package changed while importing the Study series.")
            atomic_json(destination, index)
    return {
        "name": index["name"],
        "status": "imported" if apply else "verified",
        "captured_state": state,
        "path": str(destination),
        "study_series_id": series,
        "study": index,
        "products": [product for _, plan in packages for product in plan["products"]],
        "applied": apply,
        "will_execute": False,
    }


def read_imported_series(root: Path, series: str) -> dict[str, Any]:
    """Keep availability tied to installed, exact child import receipts."""
    path = index_path(root, series)
    if not path.exists():
        raise KeyError(f"Unknown imported Study series {series!r}.")
    index = _mapping(path)
    if (
        index.get("study_series_import_version") != 1
        or index.get("study_series_id") != series
        or not index.get("packages")
    ):
        raise ValueError("Invalid imported Study series index.")
    for package in index["packages"]:
        name, execution_id = package["name"], package["execution_id"]
        if (
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}", name)
            or not re.fullmatch(r"execution-[A-Za-z0-9_-]+", execution_id)
        ):
            raise ValueError("Invalid imported native Execution reference.")
        receipt = _mapping(root / name / execution_id / "import.json")
        if (
            receipt.get("study_import_version") != 1
            or receipt.get("execution_id") != execution_id
            or receipt.get("package_id") != package["package_id"]
        ):
            raise ValueError("A native package no longer matches the imported Study series.")
    return index
