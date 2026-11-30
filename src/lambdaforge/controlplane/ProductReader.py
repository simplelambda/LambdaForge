"""Ship the controller's native product APIs without installing a scientific environment."""

from __future__ import annotations

import hashlib
import sys
import tempfile
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path, PurePosixPath

import tomli

import lambdaforge
from lambdaforge.controlplane.ClusterProfile import ClusterProfile
from lambdaforge.controlplane.PythonRuntimeResolver import PythonRuntimeResolver
from lambdaforge.controlplane.Transport import Transport


class ProductReader:
    """An ephemeral, hash-verified Python source capsule; no pip, Torch or GPU commands.

    Only explicit dependency materialization uses this reader. Native ProductRegistry and
    ProductBundle retain ownership of all identity, provenance and publication checks.
    Existing cluster environments and activation pointers are never replaced.
    """

    @staticmethod
    def archive(output: Path) -> str:
        """Capture installed native sources and the sole pure-Python product dependency."""
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for package in (lambdaforge, tomli):
                if package.__file__ is None:
                    raise ValueError("Product reader requires an installed source package.")
                root = Path(package.__file__).resolve().parent
                for source in sorted(root.rglob("*.py")):
                    if source.is_symlink():
                        raise ValueError("Product reader source cannot be symbolic.")
                    member = package.__name__ + "/" + source.relative_to(root).as_posix()
                    entry = zipfile.ZipInfo(member, date_time=(2020, 1, 1, 0, 0, 0))
                    entry.compress_type = zipfile.ZIP_DEFLATED
                    archive.writestr(entry, source.read_bytes())
        return hashlib.sha256(output.read_bytes()).hexdigest()

    @classmethod
    @contextmanager
    def command(cls, profile: ClusterProfile, transport: Transport) -> Iterator[tuple[str, ...]]:
        """Prepare a private temporary reader, then remove only its owned directory."""
        if profile.transport == "local":
            yield (sys.executable,)
            return
        assert profile.storage is not None
        # Runtime provisioning is governed by the existing profile's explicit Python policy.
        # A metadata reader must not pass through a GPU reservation command_prefix.
        runtime = PythonRuntimeResolver().resolve(replace(profile, command_prefix=()), transport)
        base = (runtime.executable, "-I", "-S", "-B")
        prepare = """
import pathlib,sys,tempfile
owner=pathlib.Path(sys.argv[1])
if not owner.is_absolute() or owner.resolve()!=owner or owner==owner.parent:
    raise ValueError('unsafe product reader owner')
owner.mkdir(parents=True,exist_ok=True)
print(tempfile.mkdtemp(prefix='.product-reader-',dir=owner))
"""
        created = transport.run((*base, "-c", prepare, profile.storage.cache_root), timeout=30)
        if created.returncode:
            raise RuntimeError("Could not prepare product reader: " + created.stderr[-1000:])
        remote = PurePosixPath(created.stdout.strip())
        if (
            not remote.is_absolute()
            or remote.parent != PurePosixPath(profile.storage.cache_root)
            or not remote.name.startswith(".product-reader-")
            or ".." in remote.parts
        ):
            raise ValueError("Provider returned an unsafe product reader directory.")
        try:
            with tempfile.TemporaryDirectory(prefix="lambdaforge-product-reader-") as temporary:
                capsule = Path(temporary) / "reader.zip"
                digest = cls.archive(capsule)
                transport.put(capsule, str(remote / "reader.zip"))
            bootstrap = """
import hashlib,pathlib,sys
capsule=pathlib.Path(sys.argv[1])
if capsule.resolve()!=capsule or capsule.is_symlink():
    raise ValueError('unsafe product reader capsule')
if hashlib.sha256(capsule.read_bytes()).hexdigest()!=sys.argv[2]:
    raise ValueError('product reader capsule checksum mismatch')
sys.path.insert(0,str(capsule))
if sys.argv[3]!='-c': raise ValueError('product reader requires an explicit script')
script=sys.argv[4];sys.argv=['-c',*sys.argv[5:]]
exec(compile(script,'<lambdaforge-product-reader>','exec'),{'__name__':'__main__'})
"""
            prefix = (*base, "-c", bootstrap, str(remote / "reader.zip"), digest)
            probe = transport.run(
                (*prefix, "-c", "from lambdaforge.products import ProductRegistry, ProductBundle"),
                timeout=60,
            )
            if probe.returncode:
                raise RuntimeError("Could not load native product reader: " + probe.stderr[-1500:])
            yield prefix
        finally:
            active_error = sys.exc_info()[0] is not None
            cleanup = """
import pathlib,shutil,sys
path,owner=pathlib.Path(sys.argv[1]),pathlib.Path(sys.argv[2])
if path.resolve()!=path or path.parent!=owner or not path.name.startswith('.product-reader-'):
    raise ValueError('unsafe product reader cleanup')
if path.exists(): shutil.rmtree(path)
"""
            try:
                result = transport.run(
                    (*base, "-c", cleanup, str(remote), profile.storage.cache_root), timeout=30
                )
                if result.returncode and not active_error:
                    raise RuntimeError("Could not clean owned product reader directory.")
            except Exception:
                if not active_error:
                    raise
