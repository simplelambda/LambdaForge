"""Generated target helper regressions; SSH placement runs only against disposable local files."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from lambdaforge.controlplane.ClusterCatalog import ClusterCatalog
from lambdaforge.controlplane.ClusterProfile import ClusterProfile
from lambdaforge.controlplane.ControlPlaneFactory import ControlPlaneFactory
from lambdaforge.controlplane.ExecutionQueue import ExecutionQueue
from lambdaforge.controlplane.ExecutionQueueService import ExecutionQueueService
from lambdaforge.controlplane.LocalTransport import LocalTransport

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX queue metadata")


class FixtureFactory(ControlPlaneFactory):
    def transport(self, profile: ClusterProfile) -> LocalTransport:
        return LocalTransport()


@pytest.fixture
def target(tmp_path: Path) -> tuple[ExecutionQueueService, ExecutionQueue]:
    profile = ClusterProfile(
        "site",
        transport="ssh",
        host="fixture.invalid",
        workspace=str(tmp_path),
        python=sys.executable,
    )
    assert profile.storage is not None
    queue = ExecutionQueue(profile.storage.state_root, profile.storage.job_root, "site")
    service = ExecutionQueueService(ClusterCatalog({"site": profile}), FixtureFactory())
    return service, queue


def owned_job(queue: ExecutionQueue, state: bytes, *, placement: str = "site") -> Path:
    directory = queue.jobs / "job-previous"
    directory.mkdir(parents=True)
    (directory / "state.json").write_bytes(state)
    (directory / "request.json").write_text(
        json.dumps({"job_id": directory.name, "cluster": placement})
    )
    return directory


@pytest.mark.parametrize("state", [b"", b"  ", b"{", b"null", b"[]", b"{}", b"\xff"])
def test_invalid_prior_state_registers_but_never_releases_owned_predecessor(target, state):
    service, queue = target
    previous = owned_job(queue, state)
    ticket = service.register("site", "job-next", ())
    assert ticket["ticket"]["blockers"] == ["job-previous"]
    assert service.register("site", "job-next", ()) == ticket
    assert queue.waiting_on("job-next", lambda _: {"state": "unknown"}) == ["job-previous"]
    row = service.snapshot("site")["entries"][0]
    assert row["job_id"] == "job-previous" and row["phase"] == "external"
    assert row["last_provider_state"] == "unavailable"
    assert "state.json" in row["observation_error"]
    assert (previous / "state.json").read_bytes() == state
    # Only a later authoritative release observation admits the successor.
    assert queue.waiting_on("job-next", lambda _: {"state": "failed", "released": True}) == []


def test_invalid_state_respects_other_placement_and_request_ownership(target):
    service, queue = target
    owned_job(queue, b"", placement="another-site")
    assert service.register("site", "job-next", ())["ticket"]["blockers"] == []


@pytest.mark.parametrize(
    "request_bytes", [None, b"", b"[]", b'{"job_id":"job-foreign","cluster":"site"}']
)
def test_missing_or_corrupt_ownership_rejects_with_actionable_diagnostic_without_mutation(
    target, request_bytes
):
    service, queue = target
    directory = owned_job(queue, b"")
    path = directory / "request.json"
    if request_bytes is None:
        path.unlink()
    else:
        path.write_bytes(request_bytes)
    with pytest.raises(RuntimeError, match=r"ownership.*|placement ownership") as failure:
        service.register("site", "job-next", ())
    assert "request.json" in str(failure.value)
    assert not queue.root.exists()


def test_valid_state_with_wrong_owner_is_not_overridden_by_request(target):
    service, queue = target
    owned_job(queue, b'{"job_id":"job-foreign","cluster":"site","state":"succeeded"}')
    with pytest.raises(RuntimeError, match="ownership mismatch"):
        service.register("site", "job-next", ())
    assert not queue.root.exists()


@pytest.mark.parametrize("kind", ["symlink", "fifo", "oversized"])
def test_unsafe_state_cannot_be_hidden_by_a_valid_request(target, tmp_path, kind):
    service, queue = target
    directory = owned_job(queue, b"")
    state = directory / "state.json"
    state.unlink()
    if kind == "symlink":
        state.symlink_to(tmp_path / "foreign")
    elif kind == "fifo":
        os.mkfifo(state)
    else:
        state.write_bytes(b" " * 1048577)
    with pytest.raises(RuntimeError, match="safely inspect|regular file|Oversized"):
        service.register("site", "job-next", ())
    assert not queue.root.exists()


def test_valid_terminal_cleanup_is_not_a_blocker_and_scientific_files_are_not_read(target):
    service, queue = target
    directory = owned_job(
        queue,
        json.dumps(
            {
                "job_id": "job-previous",
                "cluster": "site",
                "state": "succeeded",
                "scientific_cleanup_complete": True,
            }
        ).encode(),
    )
    os.mkfifo(directory / "study.json")
    os.mkfifo(directory / "result.json")
    assert service.register("site", "job-next", ())["ticket"]["blockers"] == []
