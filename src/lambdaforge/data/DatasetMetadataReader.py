"""Read native dataset metadata without a target-side scientific environment.

The target executes only standard-library bounded file reads. Native manifest,
member, partition and pagination validation remains on the controller. There is
no target package installation, GPU wrapper, cache mutation or asset scan.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Any

from lambdaforge.controlplane.ClusterProfile import ClusterProfile
from lambdaforge.controlplane.ControlPlaneFactory import ControlPlaneFactory
from lambdaforge.controlplane.Transport import Transport
from lambdaforge.data.DatasetArtifact import DatasetArtifact
from lambdaforge.data.index import DatasetIndex

# Deliberately compatible with the Python 3.9 system interpreter on older hosts.
_READ = """import base64,json,os,sys
from pathlib import Path
root=Path(sys.argv[1]);relative=sys.argv[2];offset=int(sys.argv[3]);limit=int(sys.argv[4]);expected=json.loads(sys.argv[5])
if not root.is_absolute() or any(p.is_symlink() for p in (root,*root.parents)):
 raise ValueError('Unsafe dataset root')
if not root.exists():print(json.dumps({'exists':False}));sys.exit(0)
if not root.is_dir():raise ValueError('Dataset root is not a directory')
rel=Path(relative)
if rel.is_absolute() or '..' in rel.parts:raise ValueError('Unsafe metadata path')
p=root/rel
if any(q.is_symlink() for q in (p,*p.parents)):raise ValueError('Symbolic dataset metadata')
if not p.is_file():raise ValueError('Dataset metadata is missing')
with p.open('rb') as f:
 before=os.fstat(f.fileno())
 token=[before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns]
 if expected is not None and expected!=token:
  raise ValueError('Dataset metadata changed during reading')
 f.seek(offset);data=f.read(limit)
 after=os.fstat(f.fileno());now=[after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns]
 if token!=now:raise ValueError('Dataset metadata changed during reading')
print(json.dumps({'exists':True,'token':token,'size':before.st_size,'data':base64.b64encode(data).decode('ascii')}))
"""


class DatasetMetadataReader:
    """Own bounded metadata transport while reusing DatasetArtifact and DatasetIndex."""

    CHUNK = 128 * 1024
    MANIFEST_LIMIT = 4 * 1024**2
    LINE_LIMIT = 1024**2

    def __init__(self, profile: ClusterProfile, transport: Transport) -> None:
        """Retain the selected access profile and an authenticated read transport."""
        self.profile = profile
        self.transport = transport

    def _chunk(self, root: str, relative: str, offset: int, limit: int, token=None):
        """Read at most limit bytes; reject changed files and oversized replies."""
        result = self.transport.run(
            (
                *ControlPlaneFactory.reader_command(self.profile, preferred=self.profile.python),
                "-I",
                "-S",
                "-c",
                _READ,
                root,
                relative,
                str(offset),
                str(limit),
                json.dumps(token),
            ),
            timeout=30,
        )
        if result.returncode:
            raise ValueError("Could not read dataset metadata: " + result.stderr[-1500:])
        if len(result.stdout) > limit * 2 + 4096:
            raise ValueError("Dataset metadata reply exceeds its bound.")
        value = json.loads(result.stdout)
        data = base64.b64decode(value.pop("data", ""), validate=True)
        if len(data) > limit:
            raise ValueError("Dataset metadata chunk exceeds its bound.")
        return value, data

    def _manifest(self, root: str) -> DatasetArtifact | None:
        """Validate one bounded native manifest without opening any dataset assets."""
        descriptor, data = self._chunk(root, "dataset-artifact.json", 0, self.MANIFEST_LIMIT)
        if not descriptor["exists"]:
            return None
        if descriptor["size"] > self.MANIFEST_LIMIT:
            raise ValueError("Dataset manifest exceeds the 4 MiB metadata bound.")
        if len(data) != descriptor["size"]:
            raise ValueError("Dataset manifest transfer was incomplete.")
        return DatasetArtifact.from_mapping(json.loads(data))

    @contextmanager
    def _lines(self, root: str, path: Path):
        """Expose lazy UTF-8 lines; native index pagination stops further requests."""
        relative = PurePosixPath(str(path)).relative_to(PurePosixPath(root)).as_posix()

        def rows() -> Iterator[str]:
            """Decode chunk boundaries safely and bound each persisted JSONL row."""
            offset, token, pending = 0, None, b""
            while True:
                descriptor, data = self._chunk(root, relative, offset, self.CHUNK, token)
                if not descriptor["exists"]:
                    raise ValueError("Dataset disappeared during reading.")
                token = descriptor["token"]
                if not data and offset < descriptor["size"]:
                    raise ValueError("Dataset index transfer was incomplete.")
                offset += len(data)
                pending += data
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    if len(line) > self.LINE_LIMIT:
                        raise ValueError("Dataset index row exceeds 1 MiB.")
                    yield line.decode("utf-8") + "\n"
                if len(pending) > self.LINE_LIMIT:
                    raise ValueError("Dataset index row exceeds 1 MiB.")
                if offset >= descriptor["size"]:
                    if pending:
                        yield pending.decode("utf-8")
                    return

        yield rows()

    def read(self, operation: str, root: str, *arguments: str) -> dict[str, Any]:
        """Read only inspect/member/members/summary; mutation is never supported."""
        if operation not in {"inspect", "member", "members", "summary"}:
            raise ValueError("Unsupported read-only dataset metadata operation.")
        artifact = self._manifest(root)
        if artifact is None:
            if operation != "inspect":
                raise ValueError("Dataset root is missing.")
            return {"exists": False, "manifest_valid": False, "root": root}
        if operation == "inspect":
            return {
                "exists": True,
                "manifest_valid": True,
                "root": root,
                "name": artifact.name,
                "version": artifact.version,
                "dataset_id": artifact.dataset_id,
                "content_id": artifact.content_id,
                "created_at_utc": artifact.created_at_utc,
            }
        relative = artifact.index.get("path")
        if not relative and operation == "summary":
            return {
                "dataset_id": artifact.dataset_id,
                "member_count": artifact.member_count,
                "splits": dict(artifact.splits),
                "partitions": dict(artifact.partitions),
                "targets": {},
                "partition_targets": {},
            }
        if (
            not relative
            or PurePosixPath(relative).is_absolute()
            or ".." in PurePosixPath(relative).parts
        ):
            raise ValueError("Dataset has no safe logical index.")
        index = DatasetIndex(
            str(PurePosixPath(root) / relative), opener=lambda path: self._lines(root, path)
        )
        if operation == "member":
            return index.get(arguments[0]).to_dict()
        if operation == "members":
            options = json.loads(arguments[0]) if arguments else {}
            offset, limit = int(options.get("offset", 0)), int(options.get("limit", 100))
            return index.page(
                partitions=options.get("partitions"), query=options.get("query", ""),
                filters=options.get("filters"), facets=options.get("facets", False),
                offset=offset, limit=limit,
            )
        return {
            "dataset_id": artifact.dataset_id,
            "member_count": artifact.member_count,
            "splits": dict(artifact.splits),
            "partitions": dict(artifact.partitions),
            **index.summary(),
        }
