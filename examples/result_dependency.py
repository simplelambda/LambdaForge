"""Small exact-history producer and consumer; no model or dataset is required."""

from lambdaforge import Work
from lambdaforge.work import ResultInput


class Producer(Work):
    """Register two example outputs per seed in ordinary file formats."""

    def run(self) -> None:  # type: ignore[override]
        self.outputs.file("checkpoint", filename="reference.txt").write_text(str(self.seed))
        self.outputs.file("validation-predictions", filename="predictions.json").write_json(
            {"seed": self.seed, "prediction": 0.5}
        )


class Consumer(Work):
    """Read that seed's exact reference, irrespective of the consumer variant."""

    def run(self, reference: ResultInput, variant: int) -> dict[str, int]:  # type: ignore[override]
        row = reference.select_run(seed=self.seed)
        with reference.open_artifact("checkpoint", run_id=row["run_id"]) as stream:
            source_seed = int(stream.read())
        return {"source_seed": source_seed, "variant": variant}
