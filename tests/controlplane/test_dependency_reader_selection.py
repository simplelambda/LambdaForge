"""A damaged active scientific environment must not own dependency transport selection."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from lambdaforge.controlplane.ClusterCatalog import ClusterCatalog
from lambdaforge.controlplane.ClusterProfile import ClusterProfile
from lambdaforge.controlplane.ControlPlaneFactory import ControlPlaneFactory
from lambdaforge.controlplane.DependencyMaterialization import DependencyMaterialization
from lambdaforge.controlplane.LocalTransport import LocalTransport
from lambdaforge.controlplane.ProductReader import ProductReader
from lambdaforge.products import ProductRegistry
from lambdaforge.products.models import ProductArtifact, ProductContract, StudyProduct


def broken_python(root: Path) -> Path:
    root.mkdir(parents=True)
    path = root / "python"
    path.write_text(
        '#!/bin/sh\nprintf "%s\\n" "Fatal Python error: No module named encodings" >&2\nexit 86\n'
    )
    path.chmod(0o755)
    return path


def remote_profile(tmp_path: Path, python: str) -> ClusterProfile:
    return ClusterProfile(
        "fixture",
        transport="ssh",
        host="unused.invalid",
        python=python,
        workspace=str(tmp_path / "target"),
        command_prefix=("must-not-reserve-gpu",),
    )


@pytest.mark.parametrize("stdlib_only", [False, True])
def test_exact_product_transfer_ignores_broken_active_prefix(tmp_path, monkeypatch, stdlib_only):
    """Exercise native compressed placement with local transport emulating an SSH target."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pyproject.toml").write_text('[project]\nname="reader-fixture"\n')
    source = tmp_path / "weights.bin"
    source.write_bytes(b"one-checkpoint")
    product = StudyProduct(
        "reader-fixture",
        "ModelArtifact",
        ProductContract("fixture/weights:v1", ("model",)),
        {},
        {"model": "exact"},
        {"execution_id": "fixture", "evidence_fingerprint": "sealed"},
        (
            ProductArtifact(
                "weights",
                "weights.bin",
                hashlib.sha256(source.read_bytes()).hexdigest(),
                source.stat().st_size,
                "model",
            ),
        ),
    )
    registry = ProductRegistry()
    registry.publish(product, files={"weights": source}, apply=True)
    executable = sys.executable
    if stdlib_only:
        environment = tmp_path / "stdlib-only"
        subprocess.run([sys.executable, "-m", "venv", str(environment)], check=True)
        executable = str(environment / "bin/python")
        assert (
            subprocess.run(
                [executable, "-I", "-c", "import lambdaforge"], capture_output=True
            ).returncode
            != 0
        )
    profile = remote_profile(tmp_path, executable)
    assert profile.storage is not None
    state = Path(profile.storage.state_root)
    state.mkdir(parents=True)
    broken = broken_python(tmp_path / "damaged-env")
    pointer = state / "active-environment"
    pointer.write_text(str(broken) + "\n")
    factory = ControlPlaneFactory()
    with patch.object(factory, "transport", return_value=LocalTransport()):
        service = DependencyMaterialization(ClusterCatalog({profile.name: profile}), factory)
        first = service.materialize(product.content_id, cluster=profile.name, apply=True)
        assert first["applied"] and first["transfer_bytes"] > 0 and not first["will_execute"]
        repeated = service.materialize(product.content_id, cluster=profile.name, apply=True)
        assert repeated["reused"] and repeated["transfer_bytes"] == 0
        destination = ProductRegistry(profile.storage.product_root)
        assert (
            destination.artifact_path(product.content_id, "weights").read_bytes()
            == b"one-checkpoint"
        )
        assert pointer.read_text() == str(broken) + "\n" and broken.exists()
        assert not list(Path(profile.storage.cache_root).glob(".dependency-import-*"))
        assert not list(Path(profile.storage.cache_root).glob(".product-reader-*"))
        # An actual corrupt dependency is still an error; it cannot trigger interpreter fallback.
        damaged = destination.artifact_path(product.content_id, "weights")
        damaged.chmod(0o600)
        damaged.write_bytes(b"changed content")
        with pytest.raises(RuntimeError, match="Could not inspect exact dependency destination"):
            service.materialize(product.content_id, cluster=profile.name, apply=True)


def test_framework_reader_uses_healthy_active_if_configured_python_cannot_import(tmp_path):
    unavailable = broken_python(tmp_path / "no-framework")
    profile = remote_profile(tmp_path, str(unavailable))
    assert profile.storage is not None
    state = Path(profile.storage.state_root)
    state.mkdir(parents=True)
    (state / "active-environment").write_text(sys.executable + "\n")
    command = ControlPlaneFactory.reader_command(
        profile,
        preferred=profile.python,
        require_framework=True,
    )
    result = LocalTransport().run((*command, "-c", "print('exact read')"))
    assert result.returncode == 0 and result.stdout.strip() == "exact read"
    assert "must-not-reserve-gpu" not in command


def test_no_healthy_candidate_never_executes_requested_operation(tmp_path):
    broken = broken_python(tmp_path / "broken")
    profile = remote_profile(tmp_path, str(broken))
    assert profile.storage is not None
    state = Path(profile.storage.state_root)
    state.mkdir(parents=True)
    (state / "active-environment").write_text(str(broken) + "\n")
    output = tmp_path / "must-not-exist"
    command = ControlPlaneFactory.reader_command(
        profile,
        preferred=profile.python,
        require_framework=True,
    )
    result = LocalTransport().run(
        (*command, "-c", f"from pathlib import Path;Path({str(output)!r}).touch()")
    )
    assert result.returncode == 78 and not output.exists()
    assert "No usable Python" in result.stderr and "encodings" not in result.stderr


def test_framework_probe_skips_a_working_python_without_native_apis(tmp_path, monkeypatch):
    environment = tmp_path / "stdlib-only"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(environment)], check=True)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setenv("PYTHONNOUSERSITE", "1")
    missing = str(environment / "bin/python")
    probe = subprocess.run(
        [missing, "-c", "import encodings; import lambdaforge"], capture_output=True
    )
    assert probe.returncode != 0 and b"lambdaforge" in probe.stderr
    profile = remote_profile(tmp_path, missing)
    assert profile.storage is not None
    state = Path(profile.storage.state_root)
    state.mkdir(parents=True)
    (state / "active-environment").write_text(sys.executable + "\n")
    command = ControlPlaneFactory.reader_command(profile, preferred=missing, require_framework=True)
    result = LocalTransport().run((*command, "-c", "print('framework available')"))
    assert result.returncode == 0 and result.stdout.strip() == "framework available"


def test_product_reader_isolated_and_checksum_verified(tmp_path):
    profile = remote_profile(tmp_path, sys.executable)
    transport = LocalTransport()
    with ProductReader.command(profile, transport) as command:
        result = transport.run(
            (
                *command,
                "-c",
                """
import json,sys
from lambdaforge.products import ProductRegistry,ProductBundle
print(json.dumps(sorted(set(sys.modules)&{'torch','numpy','psutil','yaml'})))
""",
            )
        )
        assert result.returncode == 0 and json.loads(result.stdout) == []

    class CorruptingTransport(LocalTransport):
        def put(self, source, destination):
            super().put(source, destination)
            Path(destination).write_bytes(b"corrupted source capsule")

    with pytest.raises(RuntimeError, match="capsule checksum mismatch"):
        with ProductReader.command(profile, CorruptingTransport()):
            pytest.fail("A corrupt capsule must never reach the requested operation.")
    assert not list(Path(profile.storage.cache_root).glob(".product-reader-*"))
