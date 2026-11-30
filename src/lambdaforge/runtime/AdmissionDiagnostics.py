"""Bounded, common presentation of coordinator status versus scientific activity."""

from collections.abc import Mapping
from typing import Any


def study_admission_lines(study: Mapping[str, Any], job_state: str = "") -> list[str]:
    counts = study.get("counts") or {}
    admission = study.get("admission") or {}
    current = admission.get("current") or {}
    state = study.get("job_state") or job_state
    pending = current.get("pending_runs") or counts.get("queued_runs", 0)
    active = counts.get("active_runs", 0)
    lines = []
    if state == "running" and pending and not active:
        lines.append(f"Coordinator running · 0 active Runs · {pending} waiting for admission")
    seen = set()
    for wait in current.get("launch_waits", ()):
        if not isinstance(wait, Mapping) or "peer-startup" not in str(wait.get("reason")):
            continue
        for row in wait.get("reservations", ()):
            if not isinstance(row, Mapping):
                continue
            reservation = row.get("reservation")
            key = (reservation, row.get("job"), row.get("gpu"))
            if key in seen:
                continue
            seen.add(key)
            lines.append(_line(row, "Admission blocker"))
            if len(seen) == 12:
                return lines
    if not seen:
        for row in current.get("provider_reservations", ()):
            if isinstance(row, Mapping):
                lines.append(_line(row, "Peer reservation in project"))
    if len(lines) > (1 if state == "running" and pending and not active else 0):
        lines.append("Review: lf storage reconcile-gpu --on CLUSTER --job JOB")
    return lines


def _line(row: Mapping[str, Any], prefix: str) -> str:
    raw = row.get("unobserved_bytes", row.get("startup_bytes"))
    memory = f"{raw / 1024**3:.2f} GiB" if isinstance(raw, (int, float)) else "unknown size"
    unresolved = row.get("unresolved_process_count")
    return (
        f"{prefix}: {row.get('reservation') or 'legacy'} · {row.get('job', 'unknown Job')} "
        f"· {row.get('gpu', '?')} · {memory} · {row.get('reason', 'unknown ownership')}"
        + (f" ({unresolved} unresolved processes)" if unresolved else "")
    )
