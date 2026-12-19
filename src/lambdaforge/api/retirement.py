"""Review and retire exact local records through native retention checks."""

from __future__ import annotations

import hashlib
import json
import re
from typing import TYPE_CHECKING, Any

from lambdaforge.agents.scope import ProjectScope
from lambdaforge.runtime.CrossProcessFileLock import CrossProcessFileLock
from lambdaforge.work.atomic import atomic_write_json

if TYPE_CHECKING:
    from lambdaforge.api.client import LambdaForgeAPI


def retire(api: LambdaForgeAPI, key: str, confirmation: str) -> dict[str, Any]:
    scope = ProjectScope(api.project_root)
    if scope.project != api._project or not re.fullmatch(r"(job|execution)-[a-z0-9-]+", key):
        raise ValueError("Select an exact Job or Execution in this project.")
    folder = ".lambdaforge/retirements"
    lock = scope.path(f"{folder}/operations.lock", internal=True)
    with CrossProcessFileLock(lock, shared=False, timeout_seconds=10, poll_interval_seconds=0.05):
        previous = None
        if confirmation:
            if not re.fullmatch("[0-9a-f]{64}", confirmation):
                raise ValueError("Invalid retirement digest.")
            receipt = f"{folder}/{confirmation}.json"
            if scope.path(receipt, internal=True).exists():
                previous = json.loads(scope.file(receipt, limit=1024**2, internal=True))
                original = {k: previous[k] for k in ("project", "key", "records")}
                if (
                    hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest()
                    != confirmation
                    or original["key"] != key
                    or original["project"] != scope.project.project_id
                ):
                    raise ValueError("Invalid retirement receipt.")
                if previous["state"] == "complete":
                    return previous
        records: list[dict[str, Any]] = []
        if key.startswith("job-"):
            pending = [key]
            seen = set()
            while pending:
                identifier = pending.pop()
                if identifier in seen:
                    continue
                seen.add(identifier)
                record = api.job_store.get(identifier)
                if (
                    record.job_id != identifier
                    or not record.state.terminal
                    or record.state.value == "planned"
                    or api.jobs.archives.status(record).verified
                    or api.jobs.series_dependents(identifier)
                    or api.jobs.result_dependents(identifier)
                ):
                    raise ValueError(f"{identifier} is active, archived or retained by evidence.")
                pending.extend(api.jobs.recovery_dependents(identifier))
                records.append(
                    {
                        "id": identifier,
                        "created": record.created_at_utc,
                        "cluster": record.cluster,
                        "state": record.state.value,
                    }
                )
            records.reverse()
        else:
            plan = api.results.delete(key)
            selected = plan.get("work", {})
            if selected.get("execution_id") != key:
                raise ValueError("Select a current exact Execution.")
            records.append(
                {
                    "id": key,
                    "fingerprint": selected.get("scientific_fingerprint"),
                    "created": selected.get("created_at_utc"),
                }
            )
        payload = {"project": scope.project.project_id, "key": key, "records": records}
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        result: dict[str, Any] = {**payload, "plan_hash": digest, "removed": []}
        if not confirmation:
            return result
        if previous:
            remaining = [row for row in previous["records"] if row["id"] not in previous["removed"]]
            if remaining != records:
                raise ValueError("Remaining scope changed. Review it again.")
            result = previous
            digest = confirmation
        if confirmation != digest:
            raise ValueError("Retirement scope changed. Review it again.")
        journal = scope.path(f"{folder}/{digest}.json", internal=True)
        result["state"] = "applying"
        atomic_write_json(journal, result)
        try:
            for entry in records:
                if key.startswith("job-"):
                    api.jobs.delete(entry["id"], deleting_jobs=[r["id"] for r in records])
                else:
                    api.results.delete(key, apply=True)
                result["removed"].append(entry["id"])
                atomic_write_json(journal, result)
            result["state"] = "complete"
        except Exception:
            result["state"] = "interrupted"
            raise
        finally:
            atomic_write_json(journal, result)
        return result
