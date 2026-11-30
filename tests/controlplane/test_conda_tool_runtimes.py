"""Isolated Conda acceptance with a tiny, generated offline package and real micromamba."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from lambdaforge import Work
from lambdaforge.cli.clusters import run_cluster_command
from lambdaforge.controlplane.ClusterCatalog import ClusterCatalog
from lambdaforge.controlplane.ClusterProfile import ClusterProfile
from lambdaforge.controlplane.ClusterService import ClusterService
from lambdaforge.controlplane.ProjectWheelBuilder import ProjectWheelBuilder
from lambdaforge.controlplane.PythonRuntimeResolver import PythonRuntimeResolver
from lambdaforge.controlplane.StorageOperations import StorageOperations
from lambdaforge.controlplane.ToolRuntimeSpecification import ToolRuntimeSpecification
from lambdaforge.work import WorkConfig, WorkRunner
from lambdaforge.work.tools import ToolService


class IsolatedExecutableWork(Work):
    def run(self) -> str:
        runtime = self.tools.runtime("example")
        return runtime.run(["lf-print", runtime.resource("share/lf-print/message")]).stdout


def project(root: Path, declaration: str) -> None:
    root.joinpath("pyproject.toml").write_text(
        '[project]\nname="conda-tool-test"\nversion="0.0.0"\n'
        '[tool.lambdaforge.tool_runtimes.example]\nmanager="conda"\n'
        'required_executables=["lf-print"]\n' + declaration
    )


def local_service(root: Path) -> ClusterService:
    return ClusterService(
        ClusterCatalog(
            {"local": ClusterProfile("local", workspace=str(root / "host"), python=sys.executable)}
        )
    )


def test_conda_dry_run_reports_independent_plan_without_provisioning(tmp_path, monkeypatch, capsys):
    project(tmp_path, 'file="tool.yml"\n')
    tmp_path.joinpath("tool.yml").write_text(
        "channels: [https://packages.example.invalid]\n"
        "dependencies: [lf-print=1.0+release.abc=0, python=3.12]\n"
    )
    result = local_service(tmp_path).bootstrap("local", project=tmp_path, dry_run=True)
    native = result.tool_runtimes[0]["native_environment"]
    assert native["platform"].startswith("linux-")
    assert native["requested_packages"] == ["lf-print=1.0+release.abc=0", "python=3.12"]
    catalog = local_service(tmp_path).catalog
    monkeypatch.setattr(ClusterCatalog, "load", lambda *_: catalog)
    assert (
        run_cluster_command(
            Namespace(
                catalog=None,
                name="local",
                cluster_command="bootstrap",
                project=tmp_path,
                wheelhouse=None,
                dry_run=True,
                json=False,
            )
        )
        == 0
    )
    output = capsys.readouterr().out
    assert "example · Conda (linux-" in output
    assert "tool.yml" in output and "python=3.12" in output
    assert not (tmp_path / "host").exists()
    assert not (tmp_path / ".lambdaforge").exists()


@pytest.mark.parametrize("dependency", ["--yes", "https://example.invalid/pkg", {"pip": ["a"]}])
def test_isolated_conda_rejects_non_matchspec_dependencies(tmp_path, dependency):
    import yaml

    project(tmp_path, 'file="tool.yml"\n')
    tmp_path.joinpath("tool.yml").write_text(yaml.safe_dump({"dependencies": [dependency]}))
    with pytest.raises((TypeError, ValueError)):
        ToolRuntimeSpecification.discover(tmp_path)


def test_missing_prepared_tool_explains_the_target_bootstrap(tmp_path, monkeypatch):
    monkeypatch.setenv("LAMBDAFORGE_TOOL_RUNTIMES_PATH", str(tmp_path / "missing.json"))
    monkeypatch.setenv("LAMBDAFORGE_CLUSTER", "test-cluster")
    with pytest.raises(RuntimeError, match="'example'.*lf clusters bootstrap test-cluster"):
        ToolService(SimpleNamespace(emit=lambda *_: None)).runtime("example")


def test_tool_only_declaration_changes_do_not_change_consumer_wheel(tmp_path, monkeypatch):
    pytest.importorskip("setuptools.build_meta")
    root = tmp_path / "project"
    root.mkdir()
    module = root / "conda_tool_fixture.py"
    module.write_text("def example(): return 1\n")
    project(
        root,
        'file="tool.yml"\n'
        '[build-system]\nrequires=["setuptools"]\n'
        'build-backend="setuptools.build_meta"\n'
        '[tool.setuptools]\npy-modules=["conda_tool_fixture"]\n',
    )
    tool_file = root / "tool.yml"
    tool_file.write_text("dependencies: [lf-print=1.0]\n")
    before_spec = ToolRuntimeSpecification.discover(root)[0]
    run = subprocess.run

    def offline_build(command, *args, **kwargs):
        if command[:4] == (sys.executable, "-m", "pip", "wheel"):
            command = (*command[:4], "--no-build-isolation", "--no-index", *command[4:])
        return run(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", offline_build)
    builder = ProjectWheelBuilder(tmp_path / "wheel-cache")
    before = builder.build(root)
    root.joinpath("pyproject.toml").write_text(
        root.joinpath("pyproject.toml").read_text().replace('file="tool.yml"', 'file="v2.yml"')
    )
    root.joinpath("v2.yml").write_text("dependencies: [lf-print=2.0]\n")
    after_spec = ToolRuntimeSpecification.discover(root)[0]
    after = builder.build(root)
    assert before_spec.contract_id != after_spec.contract_id
    assert before != after and before.name == after.name
    assert before.read_bytes() == after.read_bytes()


def package(root: Path, platform: str) -> Path:
    channel = root / "packages" / platform
    channel.mkdir(parents=True)
    archive = channel / "lf-print-1.0-0.tar.bz2"
    files = {
        "bin/lf-print": (
            b'#!/bin/sh\nprintf "%s:%s:" "${CUDA_VISIBLE_DEVICES}" "$OMP_NUM_THREADS"\n'
            b'/bin/cat "$1"\n'
        ),
        "share/lf-print/message": b"isolated\n",
    }
    index = {
        "name": "lf-print",
        "version": "1.0",
        "build": "0",
        "build_number": 0,
        "subdir": platform,
        "depends": [],
    }
    with tarfile.open(archive, "w:bz2") as output:
        records = {
            **files,
            "info/index.json": json.dumps(index).encode(),
            "info/files": ("\n".join(files) + "\n").encode(),
        }
        for name, content in records.items():
            entry = tarfile.TarInfo(name)
            entry.mode = 0o755 if name.startswith("bin/") else 0o644
            entry.size = len(content)
            output.addfile(entry, io.BytesIO(content))
    return archive


def test_real_bootstrap_installs_and_reuses_binary_only_tool(tmp_path, monkeypatch):
    manager = os.environ.get("LF_TEST_MICROMAMBA") or shutil.which("micromamba")
    if not manager:
        pytest.skip("Set LF_TEST_MICROMAMBA to an already installed micromamba executable")
    version = subprocess.check_output([manager, "--version"], text=True).strip()
    platform = PythonRuntimeResolver.platform_tag(os.uname().sysname, os.uname().machine)
    archive = package(tmp_path, platform)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    tmp_path.joinpath("tool.lock").write_text(
        f"# platform: {platform}\n@EXPLICIT\n{archive.as_uri()}#{digest}\n"
    )
    project(tmp_path, 'lockfile="tool.lock"\npackage_cache="packages"\n')

    def existing_manager(self, profile, transport, target):
        # Avoid downloading the manager; solving, installation and verification are real.
        destination = (
            Path(profile.storage.cache_root) / "runtime-managers" / f"micromamba-{version}-{target}"
        )
        if not destination.exists():
            destination.parent.mkdir(parents=True)
            shutil.copy2(manager, destination)
        return None, str(destination), version

    monkeypatch.setattr(PythonRuntimeResolver, "ensure_micromamba", existing_manager)
    service = local_service(tmp_path)
    first = service.bootstrap("local", project=tmp_path)
    binding = first.tool_runtimes[0]
    prefix = Path(binding["prefix"])
    assert first.environment_id == "existing" and not binding["reused"]
    assert not (prefix / "bin/python").exists()
    assert [row["name"] for row in binding["native_environment"]["package_inventory"]] == [
        "lf-print"
    ]
    main_path = os.environ["PATH"]
    log = SimpleNamespace(emit=lambda *args, **kwargs: None)
    profile = service.catalog.get("local")
    monkeypatch.setenv(
        "LAMBDAFORGE_TOOL_RUNTIMES_PATH",
        str(Path(profile.storage.state_root) / "tool-runtimes.json"),
    )
    config = WorkConfig.from_mapping(
        {"name": "tool-execution", "run": f"{__name__}.IsolatedExecutableWork"},
        source=tmp_path / "work.yaml",
    )
    execution = WorkRunner(execution_root=tmp_path / "runs").run(config)
    assert execution.status == "succeeded"
    run = execution.runs[0]
    assert run.primary_result.endswith(":1:isolated\n")
    assert "isolated" in (run.run_dir / "work.log").read_text()
    evidence = json.loads((run.run_dir / "environment.json").read_text())["external_tools"]
    assert any(row.get("native_environment") == binding["native_environment"] for row in evidence)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-provider-grant")
    tools = ToolService(log, max_threads=2)
    tool = tools.runtime("example")
    assert tool.run(["lf-print", tool.resource("share/lf-print/message")], threads=1).stdout == (
        "GPU-provider-grant:1:isolated\n"
    )
    assert os.environ["PATH"] == main_path
    with pytest.raises(ValueError, match="unavailable"):
        tool.run(["sh"])
    for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "LD_LIBRARY_PATH", "PATH"):
        with pytest.raises(ValueError, match="override"):
            tool.run(["lf-print"], env={key: "not-the-provider-grant"})
    with pytest.raises(ValueError, match="contained"):
        tool.resource("../tool.lock")
    (prefix / "escape").symlink_to(tmp_path / "tool.lock")
    with pytest.raises(ValueError, match="escaped"):
        tool.resource("escape")
    with tool._lease():
        assert StorageOperations._tool_runtime_busy(prefix)
    refs = StorageOperations.environment_references(
        StorageOperations._roots(profile.storage.to_dict())
    )
    assert binding["environment_id"] in refs["environments"]
    second = service.bootstrap("local", project=tmp_path)
    assert second.tool_runtimes[0]["reused"]
    assert second.tool_runtimes[0]["resolution_id"] == binding["resolution_id"]
    executable = prefix / "bin/lf-print"
    executable.chmod(0o644)
    with pytest.raises(RuntimeError, match="Conda executable verification failed"):
        service.bootstrap("local", project=tmp_path)


def test_optional_licensed_rosetta_tool_smoke(tmp_path, monkeypatch):
    """Explicit opt-in, local only, no WISDOM files or scientific Work."""
    if os.environ.get("LF_TEST_ROSETTA_LICENSE_ACCEPTED") != "1":
        pytest.skip(
            "Optional: accept the Rosetta license and set LF_TEST_ROSETTA_LICENSE_ACCEPTED=1"
        )
    assert sys.version_info[:2] == (3, 11), "Run this smoke test with an LF Python 3.11 environment"
    project(tmp_path, 'file="tool.yml"\n')
    path = tmp_path / "pyproject.toml"
    path.write_text(path.read_text().replace('"lf-print"', '"rosetta_scripts"'))
    tmp_path.joinpath("tool.yml").write_text(
        "channels: [https://conda.rosettacommons.org, conda-forge]\n"
        "dependencies: [rosetta=2026.47+release.d19ea13282=0]\n"
    )
    service = local_service(tmp_path)
    result = service.bootstrap("local", project=tmp_path)
    assert result.python == sys.executable
    binding = result.tool_runtimes[0]
    assert any(
        item["name"] == "python" and item["version"].startswith("3.12.")
        for item in binding["native_environment"]["package_inventory"]
    )
    state = Path(service.catalog.get("local").storage.state_root)
    monkeypatch.setenv("LAMBDAFORGE_TOOL_RUNTIMES_PATH", str(state / "tool-runtimes.json"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    runtime = ToolService(SimpleNamespace(emit=lambda *a, **k: None), max_threads=1).runtime(
        "example"
    )
    database = runtime.resource("database")
    assert database.is_dir()
    sample = next(path for path in database.rglob("*") if path.is_file() and path.stat().st_size)
    with runtime.resource(f"database/{sample.relative_to(database).as_posix()}").open("rb") as data:
        assert data.read(1)
    assert runtime.run(["rosetta_scripts", "-help"], cwd=tmp_path, timeout=60).returncode == 0
