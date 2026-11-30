"""Interrupted verification/publication regressions use disposable CPU-only fixtures."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from lambdaforge.controlplane.ClusterCatalog import ClusterCatalog
from lambdaforge.controlplane.ClusterProfile import ClusterProfile
from lambdaforge.controlplane.ClusterStoragePolicy import ClusterStoragePolicy
from lambdaforge.controlplane.CommandResult import CommandResult
from lambdaforge.controlplane.CudaCompatibilityResolver import CudaCompatibilityResolver
from lambdaforge.controlplane.EnvironmentVerification import run_verification
from lambdaforge.controlplane.GpuAccessPolicy import GpuAccessPolicy
from lambdaforge.controlplane.LocalTransport import LocalTransport
from lambdaforge.controlplane.ManagedEnvironmentProvider import ManagedEnvironmentProvider
from lambdaforge.controlplane.PasswordSshTransport import PasswordSshTransport
from lambdaforge.controlplane.RemoteCommandInterrupted import RemoteCommandInterrupted
from lambdaforge.controlplane.RemoteCommandTimeout import RemoteCommandTimeout
from lambdaforge.controlplane.StorageOperations import StorageOperations
from lambdaforge.controlplane.StorageService import StorageService
from lambdaforge.controlplane.TorchInstallationPlan import TorchInstallationPlan
from lambdaforge.controlplane.TorchInstallationPolicy import TorchInstallationPolicy
from tests.controlplane.test_cuda_environment_resolution import ResolutionTransport
from tests.controlplane.test_secure_cluster_customization import FakeSshClient, FakeStream
from tests.controlplane.test_storage_management import descriptor, environment


class Client(FakeSshClient):
    def __init__(self, status=0, *, lost=False):
        super().__init__()
        self.active = True
        self.calls = 0
        self.status = status
        self.lost = lost

    def get_transport(self):
        return SimpleNamespace(
            is_active=lambda: self.active,
            is_authenticated=lambda: True,
            set_keepalive=lambda _: None,
        )

    def close(self):
        self.active = False

    def exec_command(self, command, **kwargs):
        self.calls += 1
        if self.lost:
            self.active = False
            raise RuntimeError("SSH session not active")
        out, err = FakeStream(b"probe started\n"), FakeStream(b"SyntaxWarning: fixture\n")
        out.channel = SimpleNamespace(recv_exit_status=lambda: self.status)
        return None, out, err


def ssh_fixture(*clients):
    pending = iter(clients)
    return PasswordSshTransport(
        "fixture.invalid",
        password_provider=lambda: "unused-secret",
        paramiko_module=SimpleNamespace(
            SSHClient=lambda: next(pending), RejectPolicy=lambda: object()
        ),
    )


def test_missing_ssh_exit_status_retains_output_without_replay():
    client = Client(-1)
    transport = ssh_fixture(client)
    with pytest.raises(RemoteCommandInterrupted) as failure:
        transport.run(("python", "-c", "fixture"))
    assert failure.value.returncode is None
    assert "probe started" in failure.value.stdout
    assert "SyntaxWarning" in failure.value.stderr
    assert client.calls == 1


def test_dead_cached_connection_reconnects_only_for_a_new_operation():
    old, new = Client(lost=True), Client()
    transport = ssh_fixture(old, new)
    with pytest.raises(RemoteCommandInterrupted, match="unknown"):
        transport.run(("science-not-replayed",))
    assert old.calls == 1 and new.calls == 0
    assert transport.run(("new-metadata-operation",)).returncode == 0
    assert new.calls == 1 and old.calls == 1


def test_channel_drains_available_stdout_and_stderr_before_unknown_completion():
    class Channel:
        closed = True

        def __init__(self):
            self.out, self.err = [b"partial stdout"], [b"partial stderr"]

        def recv_ready(self):
            return bool(self.out)

        def recv_stderr_ready(self):
            return bool(self.err)

        def recv(self, size):
            return self.out.pop() if self.out else b""

        def recv_stderr(self, size):
            return self.err.pop() if self.err else b""

        def exit_status_ready(self):
            return True

        def recv_exit_status(self):
            return -1

    channel = Channel()
    client = Client()
    client.exec_command = lambda *a, **k: (
        None,
        SimpleNamespace(channel=channel, read=channel.recv),
        SimpleNamespace(read=channel.recv_stderr),
    )
    with pytest.raises(RemoteCommandInterrupted) as failure:
        ssh_fixture(client).run(("fixture",))
    assert failure.value.stdout == "partial stdout"
    assert failure.value.stderr == "partial stderr"


def test_real_local_timeout_preserves_partial_output_without_replay():
    with pytest.raises(RuntimeError, match="transport/timeout") as failure:

        class Deadline(LocalTransport):
            def run(self, command, **kwargs):
                return super().run(command, timeout=0.15)

        run_verification(
            Deadline(),
            (
                sys.executable,
                "-u",
                "-c",
                "import time,sys;print('started');print('warning',file=sys.stderr);time.sleep(10)",
            ),
            "final runtime",
        )
    assert "started" in str(failure.value) and "warning" in str(failure.value)


def test_closed_channel_drains_all_buffers_without_splitting_unicode():
    class Channel:
        closed = True

        def __init__(self):
            self.out = [b"a" * 65535 + b"\xc3", b"\xa9" + b"b" * 65535, b"last"]
            self.err = [b"\xc3", b"\xb1"]

        def recv_ready(self):
            return bool(self.out)

        def recv_stderr_ready(self):
            return bool(self.err)

        def recv(self, size):
            return self.out.pop(0) if self.out else b""

        def recv_stderr(self, size):
            return self.err.pop(0) if self.err else b""

        def exit_status_ready(self):
            return True

        def recv_exit_status(self):
            return 0

    channel = Channel()
    client = Client()
    client.exec_command = lambda *a, **k: (
        None,
        SimpleNamespace(channel=channel, read=channel.recv),
        SimpleNamespace(read=channel.recv_stderr),
    )
    result = ssh_fixture(client).run(("fixture",))
    assert result.stdout == "a" * 65535 + "é" + "b" * 65535 + "last"
    assert result.stderr == "ñ"


@pytest.mark.parametrize("status", [1, 3, 13, 137, -9, -1])
def test_environment_failures_retain_status_stdout_stderr_and_phase(status):
    class Transport(LocalTransport):
        def run(self, command, **kwargs):
            return CommandResult(
                status, "import/CPU operations reached", "warning then ABI mismatch"
            )

    result = run_verification(Transport(), ("fixture",), "final code layer")
    data = json.loads(result.stderr)
    assert data["exit_status"] == status  # Local -1 is real SIGHUP, unlike SSH's missing status.
    assert data["phase"] == "final code layer"
    assert data["stdout"] == result.stdout
    assert "ABI mismatch" in data["stderr"]


@pytest.mark.parametrize("timeout", [False, True])
def test_transport_loss_is_not_scientific_import_failure(timeout):
    class Transport(LocalTransport):
        def run(self, command, **kwargs):
            if timeout:
                error = RemoteCommandTimeout("fixture", 0.1)
                error.stdout = "partial stdout"
                error.stderr = "warning only"
                raise error
            raise RemoteCommandInterrupted(
                "Timeout opening channel", stdout="partial stdout", stderr="warning only"
            )

    with pytest.raises(RuntimeError, match="verification interrupted") as failure:
        ManagedEnvironmentProvider._verify(
            ClusterProfile("fixture"), Transport(), "python", None, phase="final-code-layer"
        )
    message = str(failure.value)
    assert "partial stdout" in message and "warning only" in message
    assert 'exit_status": null' in message
    assert "interoperability verification" not in message.lower()
    assert "final-code-layer" in message


def test_cpu_verification_with_historical_cuda_plan_never_calls_cuda_or_gpu_wrapper(
    tmp_path, monkeypatch
):
    torch = tmp_path / "torch.py"
    torch.write_text(
        "from types import SimpleNamespace\n__version__='fixture+cu128'\n"
        "version=SimpleNamespace(cuda='12.8')\n"
        "class cuda:\n @staticmethod\n def is_available():raise AssertionError('GPU forbidden')\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "provider-token-2")
    profile = ClusterProfile(
        "fixture",
        python=sys.executable,
        pytorch=TorchInstallationPolicy("cu128", False),
        gpu_access=GpuAccessPolicy("command", ("never-call-gpu-wrapper",)),
    )
    plan = TorchInstallationPlan(
        "cu128",
        "fixture+cu128",
        "https://example.invalid",
        "cuda",
        None,
        (),
        "3.11",
        "x86_64",
        "fixture",
        True,
    )
    result = ManagedEnvironmentProvider._verify(profile, LocalTransport(), sys.executable, plan)
    assert result.returncode == 0, result.stderr
    assert "SyntaxWarning" not in result.stderr
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "provider-token-2"


def test_cpu_wheel_resolution_does_not_invoke_site_gpu_wrapper():
    profile = ClusterProfile(
        "fixture",
        pytorch=TorchInstallationPolicy("auto", False),
        gpu_access=GpuAccessPolicy("command", ("never-call-wrapper",)),
    )
    transport = ResolutionTransport(
        driver="580.0", capabilities=("9.0",), available={"cu128": "2.11.0+cu128"}
    )
    plan = CudaCompatibilityResolver().resolve(profile, transport)
    assert plan.require_cuda is False
    assert all(command[0] != "never-call-wrapper" for command in transport.commands)


def test_actual_gpu_verification_keeps_site_grants_and_cuda_check():
    profile = ClusterProfile(
        "fixture",
        gpu_access=GpuAccessPolicy("command", ("gpu", "exec")),
        pytorch=TorchInstallationPolicy("cu128", True),
    )
    plan = TorchInstallationPlan(
        "cu128",
        "fixture",
        "https://example.invalid",
        "cuda",
        None,
        (),
        "3.11",
        "x86_64",
        "fixture",
        True,
    )

    class Recording(LocalTransport):
        def run(self, command, **kwargs):
            assert command[:2] == ("gpu", "exec")
            assert "required=True" in command[-1]
            assert "range(torch.cuda.device_count())" in command[-1]
            assert "CUDA_VISIBLE_DEVICES" not in command[-1]
            return CommandResult(0)

    assert ManagedEnvironmentProvider._verify(profile, Recording(), "python", plan).returncode == 0


def interrupted_prefix(tmp_path):
    config = descriptor(tmp_path)
    prefix = tmp_path / "cache/environments/env-interrupted"
    prefix.mkdir(parents=True)
    (prefix / "retained.bin").write_bytes(b"unfinished-prefix")
    marker = tmp_path / "cache/.environment-build-env-interrupted.lock"
    marker.mkdir()
    owner = {"host": socket.gethostname(), "pid": 2147483647, "heartbeat": time.time() - 600}
    publication = {
        "contract": "stable-prefix-v1",
        "token": "a" * 32,
        "prefix": str(prefix),
        "state": "building",
    }
    (marker / "owner.json").write_text(json.dumps(owner))
    (marker / "publication.json").write_text(json.dumps(publication))
    selections = {
        "release_builds": [{"name": marker.name, "owner": owner, "publication": publication}]
    }
    return config, prefix, marker, selections


def test_interrupted_publication_native_repair_then_targeted_cleanup_preserves_dependencies(
    tmp_path,
):
    config, prefix, marker, selections = interrupted_prefix(tmp_path)
    dependency = environment(tmp_path, "deps-retained")
    sibling = environment(tmp_path, "env-unrelated")
    plan = StorageOperations.repair_references(config, selections)
    assert plan["released_builds"][0]["publication"]["state"] == "building"
    assert marker.exists() and prefix.exists()
    StorageOperations.repair_references(config, selections, apply=True)
    assert not marker.exists() and prefix.exists()
    assert not (prefix / ".lambdaforge-environment.json").exists()
    targeted = {**config, "environments_only": True, "environment_ids": [prefix.name]}
    protected = StorageOperations.gc(targeted, {"environments": [prefix.name]}, apply=True)
    assert prefix.exists() and not protected["candidates"]
    preview = StorageOperations.gc(targeted, {})
    assert [v["name"] for v in preview["candidates"]] == [prefix.name]
    assert preview["candidates"][0]["reason"] == "interrupted-publication"
    StorageOperations.gc(targeted, {}, apply=True)
    assert not prefix.exists() and sibling.exists() and dependency.exists()
    audit = json.loads((tmp_path / "state/storage-reference-repairs.json").read_text())
    assert audit["retired_builds"][prefix.name]["publication_state"] == "interrupted"


@pytest.mark.parametrize("case", ["live", "changed", "published", "child"])
def test_interrupted_publication_cannot_retire_live_changed_or_published_ownership(tmp_path, case):
    config, prefix, marker, selections = interrupted_prefix(tmp_path)
    if case == "live":
        owner = {"host": socket.gethostname(), "pid": os.getpid(), "heartbeat": time.time()}
        (marker / "owner.json").write_text(json.dumps(owner))
        selections["release_builds"][0]["owner"] = owner
    elif case == "changed":
        publication = {**selections["release_builds"][0]["publication"], "token": "b" * 32}
        (marker / "publication.json").write_text(json.dumps(publication))
    elif case == "published":
        (prefix / ".lambdaforge-environment.json").write_text("{}")
    if case == "child":
        with subprocess.Popen(
            [sys.executable, "-c", "import time;time.sleep(20)", str(prefix / "bin/python")]
        ) as process:
            try:
                with pytest.raises(ValueError, match="descendants"):
                    StorageOperations.repair_references(config, selections, apply=True)
            finally:
                process.terminate()
                process.wait(timeout=5)
    else:
        with pytest.raises(ValueError):
            StorageOperations.repair_references(config, selections, apply=True)
    assert marker.exists() and prefix.exists()


def test_targeted_cleanup_rejects_traversal(tmp_path):
    with pytest.raises(ValueError, match="exact identities"):
        StorageOperations.gc(
            {
                **descriptor(tmp_path),
                "environments_only": True,
                "environment_ids": ["../env-owned"],
            },
            {},
            apply=True,
        )


def test_targeted_clean_does_not_erase_interrupted_publication_ownership(tmp_path):
    config, prefix, marker, selections = interrupted_prefix(tmp_path)
    unrelated = environment(tmp_path, "env-other")
    targeted = {**config, "environments_only": True, "environment_ids": [unrelated.name]}
    StorageOperations.gc(targeted, {}, apply=True)
    assert marker.exists() and (marker / "owner.json").is_file() and prefix.exists()


def test_lost_publication_cleanup_keeps_owner_for_native_repair(tmp_path):
    from pathlib import PurePosixPath

    from lambdaforge.controlplane.CacheBuildLease import CacheBuildLease

    config, prefix, marker, selections = interrupted_prefix(tmp_path)
    owner = {**selections["release_builds"][0]["owner"], "pid": os.getpid()}
    (marker / "owner.json").write_text(json.dumps(owner))
    with CacheBuildLease.maintain(LocalTransport(), PurePosixPath(marker), python=sys.executable):
        pass
    assert (marker / "owner.json").is_file() and (marker / "publication.json").is_file()


def test_native_service_repair_and_cli_target_filter_use_current_collector(
    tmp_path, monkeypatch, capsys
):
    from lambdaforge.cli.CommandLineInterface import CommandLineInterface

    config, prefix, marker, selections = interrupted_prefix(tmp_path)
    sibling = environment(tmp_path, "env-other")
    profile = ClusterProfile(
        "fixture",
        transport="ssh",
        host="not-contacted.invalid",
        workspace=str(tmp_path),
        python=sys.executable,
        storage=ClusterStoragePolicy.from_mapping(config, workspace=str(tmp_path)),
    )
    catalog = ClusterCatalog({"fixture": profile})
    jobs = SimpleNamespace(list=lambda **_: (), store=SimpleNamespace(project=None))
    factory = SimpleNamespace(transport=lambda _: LocalTransport())
    service = StorageService(catalog, factory, jobs=jobs)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    preview = service.repair("fixture", release_builds=[marker.name])
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert (
        preview["released_builds"][0]["publication"]
        == selections["release_builds"][0]["publication"]
    )
    assert prefix.name in {v["name"] for v in preview["cleanup_preview"]["candidates"]}
    service.repair("fixture", release_builds=[marker.name], apply=True)
    report = service.references("fixture")
    assert report["interrupted_publications"] == [
        {
            "environment_id": prefix.name,
            "state": "interrupted/non-ready",
            "prefix": str(prefix),
            "action": f"lf clean --environment {prefix.name} --json",
        }
    ]
    monkeypatch.setattr(ClusterCatalog, "load", classmethod(lambda *a, **k: catalog))
    import importlib

    module = importlib.import_module("lambdaforge.cli.CommandLineInterface")
    monkeypatch.setattr(module, "StorageService", lambda *a, **k: service)
    assert not marker.exists()
    arguments = ["clean", "--on", "fixture", "--environment", prefix.name, "--json"]
    assert CommandLineInterface.main(arguments) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [v["name"] for v in payload["candidates"]] == [prefix.name]
    assert prefix.exists() and sibling.exists()
    assert CommandLineInterface.main([*arguments, "--apply"]) == 0
    assert not prefix.exists() and sibling.exists()
