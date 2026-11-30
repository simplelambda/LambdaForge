"""Portable supervised CV example using indexed groups and independent binary labels."""

from pathlib import Path

import numpy as np

from lambdaforge import Work
from lambdaforge.data.index import DatasetIndex
from lambdaforge.evaluation import FoldFit, FoldPlan, cross_validate, multilabel_metrics, plan_folds


class GroupedCV(Work):
    def run(  # type: ignore[override]
        self, catalog: Path, n_splits: int = 3, split_seed: int = 42
    ) -> dict[str, float | int | None]:
        rows = {row.member_id: row for row in DatasetIndex(catalog)}
        plan = plan_folds(
            rows,
            groups={key: row.partitions["group"] for key, row in rows.items()},
            strata={key: row.targets for key, row in rows.items()},
            n_splits=n_splits,
            seed=split_seed,
        )
        return self._evaluate(rows, plan)

    def _evaluate(self, rows, plan: FoldPlan) -> dict[str, float | int | None]:
        labels = ("label_a", "label_b", "label_c")

        def fit(fold: FoldFit) -> list[float]:
            # An independent prevalence baseline; a real model fits here using only these IDs.
            values = np.array(
                [[rows[key].targets[name] for name in labels] for key in fold.training_members],
                dtype=float,
            )
            observed = np.isfinite(values)
            counts = observed.sum(axis=0)
            return ((np.nansum(values, axis=0) + 0.5) / (counts + 1)).tolist()

        def score(predictions):
            values = np.array(
                [[rows[key].targets[name] for name in labels] for key in predictions], dtype=float
            )
            report = multilabel_metrics(
                list(predictions.values()), values, labels=labels, mask=np.isfinite(values)
            )
            return {"macro_average_precision": report["macro"]["average_precision"]["value"]}

        result = cross_validate(
            plan,
            fit=fit,
            predict=lambda model, members: {key: list(model) for key in members},
            score=score,
            seed=self.seed or 0,
        )
        self.outputs.file("fold-plan", filename="fold-plan.json").write_json(plan.to_dict())
        self.outputs.file("out-of-fold", filename="oof.json").write_json(dict(result.predictions))
        return {"folds": plan.n_splits, **(result.pooled_metrics or {})}
