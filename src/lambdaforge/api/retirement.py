"""Review and retire exact local records through native retention checks."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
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
                ids = [row["id"] for row in original["records"]]
                if previous["removed"] != ids[: len(previous["removed"])]:
                    raise ValueError("Invalid retirement progress.")
                if previous["state"] == "complete":
                    if previous["removed"] != ids:
                        raise ValueError("Incomplete retirement receipt.")
                    return previous
                claimed = previous.get("deleting")
                if claimed:
                    if ids[len(previous["removed"]) :][:1] != [claimed]:
                        raise ValueError("Retirement claim differs from the reviewed scope.")
                    if key.startswith("job-"):
                        roots = [api.job_store.root, api.job_store.legacy_root]
                        absent = True
                        for root in roots:
                            if root is None:
                                continue
                            if root == api.job_store.root and not root.is_dir():
                                raise ValueError("Job storage unavailable. Inspect the claim.")
                            for suffix in (".json", ".events.jsonl"):
                                path = root / (claimed + suffix)
                                try:
                                    path.lstat()
                                except FileNotFoundError:
                                    continue
                                absent = False
                    else:
                        native = api.results.delete(key)
                        directory = Path(native["execution_dir"])
                        absent = (
                            native.get("already_deleted") is True
                            and native["work"]["execution_id"] == claimed
                            and directory.name == claimed
                            and directory.parent.parent == api.results.root
                            and not directory.exists()
                            and not directory.is_symlink()
                        )
                    if absent:
                        previous["removed"].append(claimed)
                        previous.setdefault("absent_after_claim", []).append(claimed)
                        previous.pop("deleting")
                        if claimed == key:
                            previous["state"] = "complete"
                            atomic_write_json(scope.path(receipt, internal=True), previous)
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
            if plan.get("already_deleted"):
                raise ValueError("Inspect the existing deletion receipt before continuing.")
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
                result["deleting"] = entry["id"]
                atomic_write_json(journal, result)
                if key.startswith("job-"):
                    api.jobs.delete(entry["id"], deleting_jobs=[r["id"] for r in records])
                else:
                    api.results.delete(key, apply=True)
                result["removed"].append(entry["id"])
                result.pop("deleting")
                atomic_write_json(journal, result)
            result["state"] = "complete"
        except Exception:
            result["state"] = "interrupted"
            raise
        finally:
            atomic_write_json(journal, result)
        return result
