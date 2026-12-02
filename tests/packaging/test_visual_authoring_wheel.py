"""Reproducible dirty-tree wheel and installed public-operation/native Work acceptance."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


def test_reproducible_wheel_and_installed_cpu_flow(tmp_path):
    root = Path(__file__).parents[2]
    builder = root / "tools/build_scientific_wheel.py"
    receipts = []
    for name in ("first", "second"):
        result = subprocess.run(
            [sys.executable, str(builder), str(tmp_path / name)],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-3000:]
        receipts.append(json.loads((tmp_path / name / "build-receipt.json").read_text()))
    assert receipts[0]["wheel_sha256"] == receipts[1]["wheel_sha256"]
    assert receipts[0]["packaged_content_sha256"] == receipts[1]["packaged_content_sha256"]
    wheel = tmp_path / "first" / receipts[0]["wheel"]
    assert hashlib.sha256(wheel.read_bytes()).hexdigest() == receipts[0]["wheel_sha256"]
    installed = tmp_path / "installed"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--no-index",
            "--target",
            str(installed),
            str(wheel),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    env = {
        **os.environ,
        "PYTHONPATH": str(installed),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
        "LAMBDAFORGE_DATASET_REGISTRY": str(tmp_path / "datasets.json"),
    }
    # A new consumer, not the checkout and not an editable payload. Shipped sample is copied
    # into this fixture just as a client would generate/import its own ordinary Work module.
    consumer = tmp_path / "consumer"
    consumer.mkdir()
    code = r"""
import importlib.util, json, pathlib, sys
import lambdaforge
installed = pathlib.Path(sys.argv[1])
assert pathlib.Path(lambdaforge.__file__).is_relative_to(installed)
assert "torch" not in sys.modules and "sklearn" not in sys.modules and "textual" not in sys.modules
from importlib.resources import files
assert files("lambdaforge.schemas").joinpath("cluster-profile-v1.json").is_file()
assert files("lambdaforge.schemas").joinpath("work.schema.json").is_file()
project = chr(10).join(["[project]", 'name="installed-demo"', 'version="1"', ""])
pathlib.Path("pyproject.toml").write_text(project)
pathlib.Path("sim.py").write_text(
    "from lambdaforge import Work\n"
    "class DemoWork(Work):\n"
    "    def run(self, x: float = 2.0) -> dict:\n"
    "        self.metrics.log('score', x * 3.0, step=1)\n"
    "        return {'score': x * 3.0}\n"
)
pathlib.Path("demo.yaml").write_text("name: wheel-demo\nrun: sim.DemoWork\nwith:\n  x: 4.0\n")
sys.path.insert(0, str(pathlib.Path.cwd()))
from lambdaforge.api import LambdaForgeAPI
from lambdaforge.work import WorkConfig, WorkRunner
api = LambdaForgeAPI(project_root=pathlib.Path.cwd())
assert api.capabilities()["features"]["tui"] is False
assert api.capabilities()["features"]["http_auth"] is True
result = WorkRunner().run(WorkConfig.from_yaml(pathlib.Path("demo.yaml")))
assert result.status == "succeeded", [(r.failure) for r in result.runs]
assert "torch" not in sys.modules and "textual" not in sys.modules
print(json.dumps({"installed": str(lambdaforge.__file__), "status": result.status}))
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(installed)],
        cwd=consumer,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]
    cli = subprocess.run(
        [sys.executable, "-m", "lambdaforge", "--json"],
        cwd=consumer,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert cli.returncode == 0, cli.stderr
    cli_payload = json.loads(cli.stdout)
    assert cli_payload["capabilities"]["features"]["tui"] is False
