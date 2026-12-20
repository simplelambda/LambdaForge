"""Build a local integration candidate from a disposable copy of LambdaForge."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    output = root / "dist" / "memory"
    with tempfile.TemporaryDirectory(prefix="lf-memory-") as stage:
        work = Path(stage)
        for directory in ("src", "docs", "icons", "examples"):
            shutil.copytree(
                root / directory,
                work / directory,
                ignore=shutil.ignore_patterns("*.egg-info", "__pycache__", "*.pyc"),
            )
        for path in [root / "pyproject.toml", root / "MANIFEST.in", *root.glob("*.md")]:
            shutil.copy2(path, work)
        version = work / "src/lambdaforge/_version.py"
        content = version.read_text(encoding="utf-8")
        if content.count('VERSION = "0.19.0"') != 1:
            raise RuntimeError("Review the local build label for the new base release.")
        version.write_text(
            content.replace('VERSION = "0.19.0"', 'VERSION = "0.19.0+memory.1"'),
            encoding="utf-8",
        )
        subprocess.run(
            [sys.executable, "-m", "build", "--no-isolation", "--wheel", "--sdist"],
            cwd=work,
            check=True,
            env={**os.environ, "SOURCE_DATE_EPOCH": "1767225600", "PYTHONPATH": ""},
        )
        output.mkdir(parents=True, exist_ok=True)
        for path in sorted((work / "dist").iterdir()):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            shutil.copyfile(path, output / path.name)
            print(digest, output / path.name)


if __name__ == "__main__":
    main()
