"""Dataset browsing uses native controller contracts with only target stdlib reads."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from lambdaforge.controlplane.ClusterCatalog import ClusterCatalog
from lambdaforge.controlplane.ClusterProfile import ClusterProfile
from lambdaforge.controlplane.LocalTransport import LocalTransport
from lambdaforge.data.DatasetMetadataReader import DatasetMetadataReader
from lambdaforge.data.DatasetOperations import DatasetOperations
from lambdaforge.data.DatasetPublisher import DatasetPublisher
from lambdaforge.data.DatasetRegistry import DatasetRegistry
from lambdaforge.data.DatasetService import DatasetService


@pytest.fixture
def published(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "x.txt").write_text("payload")
    registry = DatasetRegistry(tmp_path / "source.json")
    record = DatasetPublisher(registry).publish_members(
        "Fixture",
        "1",
        [
            {
                "id": f"p-{i}",
                "partitions": {"split": "train" if i % 2 else "validation"},
                "assets": {"input": "x.txt"},
            }
            for i in range(6)
        ],
        source_root=raw,
        publication_root=tmp_path / "published",
        build_provenance={"fixture": True},
        cluster="local",
    )
    return record


def test_native_metadata_reader_matches_local_operations_and_never_uses_worker(published, tmp_path):
    profile = ClusterProfile(
        "target",
        python=sys.executable,
        workspace=str(tmp_path / "host"),
        environment="managed",
        command_prefix=("must-not-claim-gpu",),
    )
    transport = LocalTransport()
    reader = DatasetMetadataReader(profile, transport)
    root = published.placements[0].root
    # Local transport intentionally returns only the interpreter, without the GPU prefix.
    for operation, args in [
        ("inspect", ()),
        ("members", (json.dumps({"offset": 1, "limit": 2, "partitions": {"split": "train"}}),)),
        ("member", ("p-3",)),
        ("summary", ()),
    ]:
        actual = reader.read(operation, root, *args)
        if operation == "inspect":
            expected = DatasetOperations.inspect(root)
        elif operation == "members":
            expected = DatasetOperations.members(
                root, offset=1, limit=2, partitions={"split": "train"}
            )
        elif operation == "member":
            expected = DatasetOperations.member(root, "p-3")
        else:
            expected = DatasetOperations.summary(root)
        assert actual == expected
    assert not (tmp_path / "host").exists()


def test_service_resolves_and_pages_remote_placement_with_broken_managed_environment(
    published, tmp_path
):
    profile = ClusterProfile(
        "remote", python=sys.executable, workspace=str(tmp_path / "host"), environment="managed"
    )
    catalog = ClusterCatalog({"local": ClusterProfile("local"), "remote": profile})
    registry = DatasetRegistry(tmp_path / "controller.json")
    record = replace(published, placements=(replace(published.placements[0], cluster="remote"),))
    registry.register(record)
    service = DatasetService(registry, catalog)
    with patch.object(
        service, "_python", side_effect=AssertionError("Damaged managed Python must never start")
    ):
        assert service.resolve_placement(record.key, "remote").physically_available
        assert service.members(record.key, cluster="remote", offset=1, limit=2)["returned"] == 2
        assert service.member(record.key, "p-4", cluster="remote")["id"] == "p-4"
    assert not (Path(profile.storage.state_root) / "active-environment").exists()


def test_target_script_isolated_from_installed_lambdaforge_and_scientific_packages(
    published, tmp_path
):
    commands = []

    class Observed(LocalTransport):
        def run(self, command, **kwargs):
            commands.append(tuple(command))
            return super().run(command, **kwargs)

    profile = ClusterProfile(
        "remote",
        transport="ssh",
        host="fixture",
        python=sys.executable,
        workspace=str(tmp_path / "host"),
        command_prefix=("gpu", "expensive"),
    )
    reader = DatasetMetadataReader(profile, Observed())
    assert reader.read("member", published.placements[0].root, "p-2")["id"] == "p-2"
    assert all(c[0] == "sh" and c[4] == sys.executable for c in commands)
    assert all("gpu" not in c for c in commands)
    assert all("-I" in c and "-S" in c for c in commands)


def test_metadata_read_rejects_unsafe_paths_and_mutations(published, tmp_path):
    reader = DatasetMetadataReader(
        ClusterProfile("remote", python=sys.executable), LocalTransport()
    )
    with pytest.raises(ValueError, match="Unsupported"):
        reader.read("delete", published.placements[0].root)
    link = tmp_path / "symlink"
    link.symlink_to(published.placements[0].root, target_is_directory=True)
    with pytest.raises(ValueError, match="Unsafe"):
        reader.read("inspect", str(link))
    root = Path(published.placements[0].root)
    manifest = root / "dataset-artifact.json"
    value = json.loads(manifest.read_text())
    value["index"]["path"] = "../escape"
    manifest.chmod(0o600)
    manifest.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        reader.read("member", str(root), "p-1")


def test_large_index_is_chunked_and_detects_change_between_chunks(published, tmp_path, monkeypatch):
    reader = DatasetMetadataReader(
        ClusterProfile("remote", python=sys.executable), LocalTransport()
    )
    reader.CHUNK = 32
    root = published.placements[0].root
    original = reader._chunk
    changed = False

    def change(root, relative, offset, limit, token=None):
        nonlocal changed
        if relative != "dataset-artifact.json" and offset and not changed:
            changed = True
            path = Path(root) / relative
            path.chmod(0o600)
            path.write_bytes(path.read_bytes() + b"\n")
        return original(root, relative, offset, limit, token)

    monkeypatch.setattr(reader, "_chunk", change)
    with pytest.raises(ValueError, match="changed"):
        reader.read("members", root, json.dumps({"limit": 5}))
