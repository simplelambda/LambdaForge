"""Execute the real remote projection locally; never install or mutate native prefixes."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import PurePosixPath

import pytest

from lambdaforge.controlplane.CommandResult import CommandResult
from lambdaforge.controlplane.LocalTransport import LocalTransport
from lambdaforge.controlplane.ManagedEnvironmentProvider import ManagedEnvironmentProvider
from tests.controlplane.test_native_environment import _native_plan, _profile


class MetadataTransport(LocalTransport):
    def __init__(self, prefix, listing):
        self.prefix = prefix
        self.listing = listing
        self.output = None

    def run(self, command, **kwargs):
        if "list" in command:
            return CommandResult(0, json.dumps(self.listing))
        code = next(v for v in command if v.startswith("# lambdaforge-conda-meta-inventory"))
        result = subprocess.run(
            [sys.executable, "-c", code, str(self.prefix / "conda-meta")],
            capture_output=True,
            text=True,
            check=False,
        )
        self.output = result.stdout
        return CommandResult(result.returncode, result.stdout, result.stderr)


def fixture_inventory(tmp_path):
    native = _native_plan()
    directory = tmp_path / "conda-meta"
    directory.mkdir()
    rows = [dict(value) for value in native.package_inventory]
    for i, row in enumerate(rows):
        # The unconsumed arrays exceed 6 MiB while the scientific identity fields stay tiny.
        (directory / f"record-{i}.json").write_text(
            json.dumps({**row, "files": ["x" * 3_200_000], "paths_data": {"paths": []}})
        )
    return native, rows


def test_six_megabytes_of_valid_conda_records_produce_small_exact_inventory(tmp_path):
    native, rows = fixture_inventory(tmp_path)
    transport = MetadataTransport(tmp_path, rows)
    before = {p: p.read_bytes() for p in (tmp_path / "conda-meta").iterdir()}
    result = ManagedEnvironmentProvider._verify_native_inventory(
        _profile(), transport, PurePosixPath(tmp_path), native, None
    )
    assert result.returncode == 0, result.stderr
    assert len(transport.output.encode()) < 11_000
    assert json.loads(transport.output) == rows
    assert all(p.read_bytes() == value for p, value in before.items())


@pytest.mark.parametrize(
    "mutation", ["invalid", "duplicate", "missing", "build", "channel", "unmanaged"]
)
def test_compact_inventory_still_rejects_corruption_and_exact_identity_differences(
    tmp_path, mutation
):
    native, rows = fixture_inventory(tmp_path)
    directory = tmp_path / "conda-meta"
    original = directory / "record-0.json"
    if mutation == "invalid":
        original.write_text('{"unterminated":')
    elif mutation == "duplicate":
        (directory / "duplicate.json").write_text(original.read_text())
    elif mutation == "missing":
        original.unlink()
    elif mutation in {"channel", "build"}:
        value = json.loads(original.read_text())
        value[mutation] = "different"
        original.write_text(json.dumps(value))
        rows[0][mutation] = "different"
    elif mutation == "unmanaged":
        rows.append({**rows[0], "name": "not-owned"})
    result = ManagedEnvironmentProvider._verify_native_inventory(
        _profile(), MetadataTransport(tmp_path, rows), PurePosixPath(tmp_path), native, None
    )
    assert result.returncode != 0
    if mutation == "invalid":
        assert "Malformed/unreadable installed Conda metadata" in result.stderr
    elif mutation == "duplicate":
        assert "duplicate package" in result.stderr
    elif mutation in {"missing", "unmanaged"}:
        assert "missing for installed package" in result.stderr
    else:
        assert "package difference" in result.stderr


def test_truncated_response_is_not_misdiagnosed_as_corrupt_files(tmp_path):
    native, rows = fixture_inventory(tmp_path)

    class Truncated(MetadataTransport):
        def run(self, command, **kwargs):
            result = super().run(command, **kwargs)
            return CommandResult(0, result.stdout[:20]) if "list" not in command else result

    result = ManagedEnvironmentProvider._verify_native_inventory(
        _profile(), Truncated(tmp_path, rows), PurePosixPath(tmp_path), native, None
    )
    assert "transport/protocol" in result.stderr and "preserve the prefix" in result.stderr


def test_build_string_and_base_url_aliases_remain_exact(tmp_path):
    native, rows = fixture_inventory(tmp_path)
    for path in (tmp_path / "conda-meta").iterdir():
        value = json.loads(path.read_text())
        value["build_string"] = value.pop("build")
        value["base_url"] = value.pop("channel")
        path.write_text(json.dumps(value))
    for row in rows:
        row["build_string"] = row.pop("build")
        row["base_url"] = row.pop("channel")
    result = ManagedEnvironmentProvider._verify_native_inventory(
        _profile(), MetadataTransport(tmp_path, rows), PurePosixPath(tmp_path), native, None
    )
    assert result.returncode == 0, result.stderr
