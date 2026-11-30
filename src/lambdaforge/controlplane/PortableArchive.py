"""Standard-library extraction shared by native portable dependency imports."""

import shutil
import zipfile
from pathlib import Path


def extract_safe(archive: Path, destination: Path) -> None:
    """Extract only regular ZIP members below the destination."""
    root = destination.resolve()
    with zipfile.ZipFile(archive, "r") as package:
        names: set[str] = set()
        for member in package.infolist():
            path = Path(member.filename)
            if (
                path.is_absolute()
                or ".." in path.parts
                or "\\" in member.filename
                or path.as_posix() != member.filename.rstrip("/")
                or path.as_posix() in names
            ):
                raise ValueError(f"Unsafe path in Study export archive: {member.filename}")
            names.add(path.as_posix())
            mode = member.external_attr >> 16
            if mode and (mode & 0o170000) not in {0, 0o040000, 0o100000}:
                raise ValueError(
                    f"Unsafe non-regular entry in Study export archive: {member.filename}"
                )
            target = (root / path).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Study export entry escaped its destination: {member.filename}")
        for member in package.infolist():
            target = root / member.filename
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with package.open(member, "r") as source, target.open("wb") as destination_stream:
                shutil.copyfileobj(source, destination_stream, length=1024 * 1024)
