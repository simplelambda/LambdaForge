"""Real offline Forge-managed dependency deployment milestone tests.

Exercises actual ``ManagedEnvironmentProvider.prepare(...)`` with ``LocalTransport``
and controlled local offline wheelhouses (zero network / PyPI, zero manual pip installs).
"""

from __future__ import annotations

import base64
import hashlib
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from lambdaforge.controlplane.ClusterProfile import ClusterProfile
from lambdaforge.controlplane.ClusterService import ClusterService
from lambdaforge.controlplane.ExecutionBundle import ExecutionBundle
from lambdaforge.controlplane.LocalTransport import LocalTransport
from lambdaforge.controlplane.ManagedEnvironmentProvider import ManagedEnvironmentProvider
from lambdaforge.controlplane.python_runtime import PythonRuntime


def _wheel_record_line(path: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
    return f"{path},sha256={digest},{len(data)}"


def _build_pure_python_wheel(
    out_dir: Path,
    *,
    name: str,
    version: str,
    files: dict[str, bytes],
    requires_dist: tuple[str, ...] = (),
) -> Path:
    """Create a standards-compliant PEP 427 pure-Python wheel without network access."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dist = name.replace("-", "_")
    wheel_path = out_dir / f"{dist}-{version}-py3-none-any.whl"
    dist_info = f"{dist}-{version}.dist-info"

    metadata_lines = [
        "Metadata-Version: 2.1",
        f"Name: {name}",
        f"Version: {version}",
        *[f"Requires-Dist: {req}" for req in requires_dist],
        "",
    ]
    wheel_lines = [
        "Wheel-Version: 1.0",
        "Generator: lambdaforge-test-wheel-builder",
        "Root-Is-Purelib: true",
        "Tag: py3-none-any",
        "",
    ]

    entries: dict[str, bytes] = dict(files)
    entries[f"{dist_info}/METADATA"] = "\n".join(metadata_lines).encode("utf-8")
    entries[f"{dist_info}/WHEEL"] = "\n".join(wheel_lines).encode("utf-8")

    record_lines = [_wheel_record_line(p, d) for p, d in sorted(entries.items())]
    record_lines.append(f"{dist_info}/RECORD,,")
    entries[f"{dist_info}/RECORD"] = ("\n".join(record_lines) + "\n").encode("utf-8")

    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for arcname, data in sorted(entries.items()):
            archive.writestr(arcname, data)
    return wheel_path


def _build_lambdatrain_wheel(out_dir: Path) -> Path:
    """Package read-only sibling ../LambdaTrain/src into an offline PEP 427 wheel."""
    repo_root = Path(__file__).resolve().parents[1]
    lt_src = repo_root.parent / "LambdaTrain" / "src"
    if not (lt_src / "lambdatrain").is_dir():
        pytest.skip("Read-only sibling LambdaTrain repository not present.")
    files: dict[str, bytes] = {}
    for py_file in sorted((lt_src / "lambdatrain").rglob("*.py")):
        rel = py_file.relative_to(lt_src).as_posix()
        files[rel] = py_file.read_bytes()
    return _build_pure_python_wheel(
        out_dir,
        name="lambdatrain",
        version="0.1.0",
        files=files,
        requires_dist=(),
    )


def _make_local_profile(root: Path) -> ClusterProfile:
    profile = ClusterProfile(
        name="local-managed",
        transport="local",
        scheduler="local",
        environment="managed",
        python=sys.executable,
        workspace=str(root / "workspace"),
    )
    assert profile.storage is not None
    Path(profile.storage.state_root).mkdir(parents=True, exist_ok=True)
    return profile


def _stage_bundle(
    remote_dir: Path,
    *,
    env_id: str,
    package_wheels: tuple[Path, ...],
    wheelhouse_wheels: tuple[Path, ...],
    code_fingerprint: str = "sha256:code-v1",
) -> ExecutionBundle:
    (remote_dir / "packages").mkdir(parents=True, exist_ok=True)
    (remote_dir / "wheelhouse").mkdir(parents=True, exist_ok=True)
    for whl in package_wheels:
        (remote_dir / "packages" / whl.name).write_bytes(whl.read_bytes())
    for whl in wheelhouse_wheels:
        (remote_dir / "wheelhouse" / whl.name).write_bytes(whl.read_bytes())
    return ExecutionBundle(
        bundle_id=f"bundle-{env_id}",
        directory=remote_dir,
        config_path=remote_dir / "work.yaml",
        manifest_path=remote_dir / "bundle.json",
        size_bytes=sum(whl.stat().st_size for whl in (*package_wheels, *wheelhouse_wheels)),
        environment_id=env_id,
        environment_policy={},  # No PyTorch plan!
        package_names=tuple(whl.name for whl in package_wheels),
        offline=True,
    )


def test_managed_non_ml_deployment_offline_wheelhouse_reuse_invalidation_and_recovery(
    tmp_path: Path,
) -> None:
    """Real ManagedEnvironmentProvider offline install, no-torch verify, reuse, invalidation, and recovery."""
    profile = _make_local_profile(tmp_path / "cluster")
    transport = LocalTransport()
    provider = ManagedEnvironmentProvider()

    # Build controlled local wheels (no network / PyPI)
    wheels_src = tmp_path / "wheels_src"
    lf_wheel = _build_pure_python_wheel(
        wheels_src,
        name="lambdaforge",
        version="0.19.0",
        files={"lambdaforge/__init__.py": b'__version__ = "0.19.0"\n'},
    )
    dep_v1 = _build_pure_python_wheel(
        wheels_src,
        name="forge-demo-dep",
        version="0.1.0",
        files={
            "forge_demo_dep/__init__.py": (
                b"VERSION = '0.1.0'\ndef compute(x: int) -> int:\n    return x * 3\n"
            ),
        },
    )
    dep_v2 = _build_pure_python_wheel(
        wheels_src,
        name="forge-demo-dep",
        version="0.2.0",
        files={
            "forge_demo_dep/__init__.py": (
                b"VERSION = '0.2.0'\ndef compute(x: int) -> int:\n    return x * 10\n"
            ),
        },
    )
    consumer_v1 = _build_pure_python_wheel(
        wheels_src,
        name="demo-consumer",
        version="0.1.0",
        files={
            "demo_consumer/__init__.py": (
                b"import forge_demo_dep\n"
                b"def run_science(x: int) -> dict:\n"
                b"    return {'consumer': '0.1.0', 'dep': forge_demo_dep.VERSION, 'val': forge_demo_dep.compute(x)}\n"
            ),
        },
        requires_dist=("forge-demo-dep==0.1.0",),
    )
    consumer_v1_code_edit = _build_pure_python_wheel(
        wheels_src,
        name="demo-consumer",
        version="0.1.1",
        files={
            "demo_consumer/__init__.py": (
                b"import forge_demo_dep\n"
                b"def run_science(x: int) -> dict:\n"
                b"    return {'consumer': '0.1.1', 'dep': forge_demo_dep.VERSION, 'val': forge_demo_dep.compute(x) + 1}\n"
            ),
        },
        requires_dist=("forge-demo-dep==0.1.0",),
    )
    consumer_v2_dep_bump = _build_pure_python_wheel(
        wheels_src,
        name="demo-consumer",
        version="0.2.0",
        files={
            "demo_consumer/__init__.py": (
                b"import forge_demo_dep\n"
                b"def run_science(x: int) -> dict:\n"
                b"    return {'consumer': '0.2.0', 'dep': forge_demo_dep.VERSION, 'val': forge_demo_dep.compute(x)}\n"
            ),
        },
        requires_dist=("forge-demo-dep==0.2.0",),
    )

    # 1. Initial preparation: installs consumer_v1 + resolves forge-demo-dep==0.1.0 offline without PyTorch
    remote_v1 = tmp_path / "remote_v1"
    bundle_v1 = _stage_bundle(
        remote_v1,
        env_id="env-nonml-v1",
        package_wheels=(lf_wheel, consumer_v1),
        wheelhouse_wheels=(dep_v1, dep_v2),
    )
    prepared_v1 = provider.prepare(profile, transport, bundle_v1, remote_bundle_dir=remote_v1)
    assert prepared_v1.reused is False
    assert Path(prepared_v1.python).is_file()

    # Verify scientific code runs inside the managed venv AND torch is NOT installed
    out_v1 = subprocess.run(
        [
            prepared_v1.python,
            "-c",
            "import importlib.util, json, demo_consumer; "
            "assert importlib.util.find_spec('torch') is None; "
            "print(json.dumps(demo_consumer.run_science(5)))",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert out_v1.returncode == 0, out_v1.stderr
    assert '"val": 15' in out_v1.stdout and '"dep": "0.1.0"' in out_v1.stdout

    # 2. Parameter-only change -> exact same environment_id is REUSED without rebuild
    reused_v1 = provider.prepare(profile, transport, bundle_v1, remote_bundle_dir=remote_v1)
    assert reused_v1.reused is True
    assert reused_v1.python == prepared_v1.python

    # 3. Code-only change (consumer 0.1.1, same dep 0.1.0) -> builds new code env cleanly
    remote_code = tmp_path / "remote_code"
    bundle_code = _stage_bundle(
        remote_code,
        env_id="env-nonml-v1-code2",
        package_wheels=(lf_wheel, consumer_v1_code_edit),
        wheelhouse_wheels=(dep_v1, dep_v2),
        code_fingerprint="sha256:code-v2",
    )
    prepared_code = provider.prepare(profile, transport, bundle_code, remote_bundle_dir=remote_code)
    assert prepared_code.reused is False
    out_code = subprocess.run(
        [
            prepared_code.python,
            "-c",
            "import json, demo_consumer; print(json.dumps(demo_consumer.run_science(5)))",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert out_code.returncode == 0, out_code.stderr
    assert '"consumer": "0.1.1"' in out_code.stdout and '"val": 16' in out_code.stdout

    # 4. Dependency change (dep 0.2.0) -> invalidates and builds new env while v1 stays intact
    remote_v2 = tmp_path / "remote_v2"
    bundle_v2 = _stage_bundle(
        remote_v2,
        env_id="env-nonml-v2-dep2",
        package_wheels=(lf_wheel, consumer_v2_dep_bump),
        wheelhouse_wheels=(dep_v1, dep_v2),
    )
    prepared_v2 = provider.prepare(profile, transport, bundle_v2, remote_bundle_dir=remote_v2)
    assert prepared_v2.reused is False
    out_v2 = subprocess.run(
        [
            prepared_v2.python,
            "-c",
            "import json, demo_consumer; print(json.dumps(demo_consumer.run_science(5)))",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert out_v2.returncode == 0, out_v2.stderr
    assert '"dep": "0.2.0"' in out_v2.stdout and '"val": 50' in out_v2.stdout

    # 5. Interrupted preparation recovery: unsealed partial prefix fails closed with preservation
    # diagnostic (never silently clobbered), then recovers cleanly after explicit cleanup.
    interrupted_id = "env-interrupted-recovery"
    partial_dir = Path(profile.storage.environment_root) / interrupted_id
    partial_dir.mkdir(parents=True, exist_ok=True)
    (partial_dir / "stale-partial-file.txt").write_text("incomplete", encoding="utf-8")
    bundle_recover = _stage_bundle(
        tmp_path / "remote_recover",
        env_id=interrupted_id,
        package_wheels=(lf_wheel, consumer_v1),
        wheelhouse_wheels=(dep_v1,),
    )
    with pytest.raises(RuntimeError, match="without a reusable readiness receipt"):
        provider.prepare(
            profile, transport, bundle_recover, remote_bundle_dir=tmp_path / "remote_recover"
        )
    # After explicit operator/GC cleanup of the abandoned unreferenced prefix, retry succeeds
    import shutil

    shutil.rmtree(partial_dir)
    recovered = provider.prepare(
        profile, transport, bundle_recover, remote_bundle_dir=tmp_path / "remote_recover"
    )
    assert recovered.reused is False
    assert (partial_dir / ".lambdaforge-environment.json").is_file()

    # 6. Concurrent preparation protection: two threads racing the same env_id serialize safely
    concurrent_id = "env-concurrent-race"
    remote_conc = tmp_path / "remote_conc"
    bundle_conc = _stage_bundle(
        remote_conc,
        env_id=concurrent_id,
        package_wheels=(lf_wheel, consumer_v1),
        wheelhouse_wheels=(dep_v1,),
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(
            provider.prepare, profile, transport, bundle_conc, remote_bundle_dir=remote_conc
        )
        f2 = pool.submit(
            provider.prepare, profile, transport, bundle_conc, remote_bundle_dir=remote_conc
        )
        r1, r2 = f1.result(), f2.result()
    assert r1.python == r2.python
    assert sorted([r1.reused, r2.reused]) == [False, True]


def test_managed_lambdatrain_cpu_deployment_from_local_wheelhouse(tmp_path: Path) -> None:
    """Real Forge-managed offline deployment of LambdaTrain on CPU without PyTorch."""
    wheels_src = tmp_path / "wheels_src"
    lf_wheel = _build_pure_python_wheel(
        wheels_src,
        name="lambdaforge",
        version="0.19.0",
        files={"lambdaforge/__init__.py": b'__version__ = "0.19.0"\n'},
    )
    lt_wheel = _build_lambdatrain_wheel(wheels_src)
    consumer_wheel = _build_pure_python_wheel(
        wheels_src,
        name="demo-lt-project",
        version="0.1.0",
        files={
            "demo_lt_project/__init__.py": (
                b"import importlib.metadata, importlib.util, sys, sysconfig\n"
                b"from pathlib import Path\n"
                b"def verify_cpu_grant() -> dict:\n"
                b"    ver = importlib.metadata.version('lambdatrain')\n"
                b"    res_file = Path(sysconfig.get_path('purelib')) / 'lambdatrain' / 'core' / 'types.py'\n"
                b"    spec = importlib.util.spec_from_file_location('lt_res', res_file)\n"
                b"    mod = importlib.util.module_from_spec(spec)\n"
                b"    sys.modules['lt_res'] = mod\n"
                b"    spec.loader.exec_module(mod)\n"
                b"    g = mod.ResourceGrant(accelerator='cpu', max_cpu_threads=2)\n"
                b"    return {'lambdatrain_version': ver, 'accelerator': g.accelerator, 'threads': g.max_cpu_threads}\n"
            ),
        },
        requires_dist=("lambdatrain==0.1.0",),
    )

    profile = _make_local_profile(tmp_path / "cluster")
    transport = LocalTransport()
    provider = ManagedEnvironmentProvider()

    remote_dir = tmp_path / "remote_lt"
    bundle = _stage_bundle(
        remote_dir,
        env_id="env-lambdatrain-cpu",
        package_wheels=(lf_wheel, consumer_wheel),
        wheelhouse_wheels=(lt_wheel,),
    )
    prepared = provider.prepare(profile, transport, bundle, remote_bundle_dir=remote_dir)
    assert prepared.reused is False

    out = subprocess.run(
        [
            prepared.python,
            "-c",
            "import importlib.util, json, demo_lt_project; "
            "assert importlib.util.find_spec('torch') is None; "
            "print(json.dumps(demo_lt_project.verify_cpu_grant()))",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    assert '"accelerator": "cpu"' in out.stdout and '"threads": 2' in out.stdout


def test_non_pytorch_project_skips_cuda_resolver_during_cluster_bootstrap(tmp_path: Path) -> None:
    """ClusterService.bootstrap must NOT invoke CudaCompatibilityResolver for non-PyTorch projects."""
    project = tmp_path / "non_ml_proj"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        '[project]\nname="non-ml-gpu"\nversion="0.1.0"\ndependencies=["numpy"]\n',
        encoding="utf-8",
    )

    class _ForbidCudaResolver:
        def resolve(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError(
                "CudaCompatibilityResolver must not be called for non-PyTorch project"
            )

    class _FakeRuntimeResolver:
        def resolve(self, *args: Any, **kwargs: Any) -> PythonRuntime:
            return PythonRuntime(
                runtime_id="py-310",
                executable=sys.executable,
                version="3.10.20",
                implementation="cpython",
                system="Linux",
                architecture="x86_64",
                provider="existing",
                provider_version="3.10.20",
                managed=False,
                ready=True,
                action="reuse",
            )

    profile = _make_local_profile(tmp_path / "cluster")

    class _FakeCatalog:
        project = None

        def get(self, name: str) -> ClusterProfile:
            assert name == "local-managed"
            return profile

    class _FakeFactory:
        def transport(self, _profile: ClusterProfile) -> LocalTransport:
            return LocalTransport()

    service = ClusterService(
        catalog=_FakeCatalog(),  # type: ignore[arg-type]
        factory=_FakeFactory(),  # type: ignore[arg-type]
        cuda_resolver=_ForbidCudaResolver(),  # type: ignore[arg-type]
        runtime_resolver=_FakeRuntimeResolver(),  # type: ignore[arg-type]
    )
    planned = service.bootstrap("local-managed", project=project, dry_run=True)
    assert planned.planned is True
    assert planned.pytorch is None
