"""Tiny CPU consumer for measuring native recovery dispatcher concurrency."""

import json
import time
from pathlib import Path

from lambdaforge.work import Work


class ConcurrentRecoveryWork(Work):
    def run(self, markers: str, choice: int = 0) -> dict[str, float]:  # type: ignore[override]
        count = (
            self.checkpoints.load_json("count.json")["count"]
            if self.checkpoints.exists("count.json")
            else 0
        )
        self.checkpoints.save_json("count.json", {"count": count + 1})
        tag = f"{choice}-{self.seed}-{count}"
        root = Path(markers)
        started = time.monotonic()
        time.sleep(0.08)
        root.joinpath(tag + ".json").write_text(json.dumps([started, time.monotonic()]))
        if choice == 0 and self.seed == 1801 and count == 0:
            raise RuntimeError("fixture consumer bug after checkpoint")
        self.metrics.log("score", float(choice), step=3)
        self.outputs.file("report", filename="report.json").write_json(
            {"seed": self.seed, "choice": choice}
        )
        return {"score": float(choice)}
