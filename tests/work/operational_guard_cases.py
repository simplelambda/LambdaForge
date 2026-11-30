"""Durable generic allocation-guard fixtures, independent of scientific applications."""

from pathlib import Path

from lambdaforge import Work
from lambdaforge.data.DatasetArtifact import DatasetArtifact
from lambdaforge.data.index import DatasetIndex
from lambdaforge.work import ManagedFile, RecoveryAllocationGuard


class GuardedProducer(Work):
    recovery_allocation_guards = {
        "allocation_limit": RecoveryAllocationGuard(
            reason="Only reject identical allocations; never resample or alter scientific targets."
        )
    }

    def run(self, source: Path, allocation_limit: int, spacing: float = 0.5) -> dict:  # type: ignore[override]
        if source.is_dir():
            artifact = DatasetArtifact.read_json(source / "dataset-artifact.json")
            member = next(iter(DatasetIndex(source / artifact.index["path"])))
            content = (source / member.assets["data"].path).read_bytes()
        else:
            content = source.read_bytes()
        for index in range(84):
            for kind in ("reference", "query"):
                key = f"{kind}/{index}.bin"
                expected = content + str(index).encode()

                def produce(path: Path, expected=expected, key=key) -> None:
                    if self.resuming:
                        raise AssertionError(f"Compatible expensive producer rebuilt: {key}")
                    path.write_bytes(expected)

                def validate(path: ManagedFile, expected: bytes = expected) -> bool:
                    return path.read_bytes() == expected

                self.checkpoints.file(
                    key,
                    build=produce,
                    validate=validate,
                )
        if allocation_limit < 8_000_000:
            raise MemoryError("preventive allocation guard, not OS OOM")
        if allocation_limit == 9_000_000 and not self.checkpoints.exists("interrupt-once.json"):
            self.checkpoints.save_json("interrupt-once.json", True)
            raise RuntimeError("fixture interruption after approved recovery")
        return {"effective_guard": allocation_limit, "spacing": spacing, "preserved": 168}
