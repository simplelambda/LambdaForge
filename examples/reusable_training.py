"""Synthetic examples of resumable training and reusable evaluation inside one Work."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import torch

from lambdaforge import Work
from lambdaforge.evaluation import GroupAssignment, group_diagnostics, multilabel_metrics
from lambdaforge.topology import MergeTree, SuperlevelMergeTree
from lambdaforge.training import TorchCheckpoint
from lambdaforge.training.orchestration import JTTRound, JTTStart, iterative_jtt
from lambdaforge.work.managed import ManagedFile


class ReusableTraining(Work):
    def run(self, start_from: str = "best") -> dict[str, Any]:  # type: ignore[override]
        if start_from != "initial" and start_from != "best":
            raise ValueError("Choose initial or best.")
        policy: JTTStart = "initial" if start_from == "initial" else "best"
        completed = self.train_torch()
        train = {"a": 0.0, "b": 0.0, "c": 1.0}
        validation = (0.0, 1.0, 1.0)
        self.checkpoints.file("pretrained.json", build=lambda path: path.write_text("0.4"))

        def predict(model: ManagedFile) -> float:
            return float(json.loads(model.path.read_text()))

        def fit(round_: JTTRound) -> None:
            estimate = sum(train[key] * round_.weights[key] for key in round_.training_ids)
            estimate /= sum(round_.weights.values())
            next_model = (predict(round_.source) + estimate) / 2
            self.checkpoints.file(
                round_.checkpoint_key, build=lambda path: path.write_text(json.dumps(next_model))
            )

        def scan(model: ManagedFile, ids: tuple[str, ...]) -> dict[str, bool | None]:
            positive = predict(model) >= 0.5
            return {key: positive != bool(train[key]) for key in ids}

        jtt = iterative_jtt(
            self.checkpoints,
            train,
            protocol_id="prevalence/validation:v1",
            initial_checkpoint="pretrained.json",
            fit=fit,
            scan=scan,
            evaluate=lambda model: sum((predict(model) - y) ** 2 for y in validation),
            mode="min",
            max_rounds=3,
            start_from=policy,
        )
        self.outputs.file("jtt-history", filename="jtt.json").write_json(jtt.history)
        groups = group_diagnostics(
            ["a", "b", "c", "d"],
            [[0.8], [0.2], [0.6], [float("nan")]],
            [[1], [0], [1], [1]],
            assignments={
                "a": GroupAssignment("assigned", "batch-a"),
                "b": GroupAssignment("assigned", "batch-a"),
                "c": GroupAssignment("weak", "batch-a", 0.1),
            },
            score=lambda p, y, mask: multilabel_metrics(p, y, labels=["label"], mask=mask),
        )
        self.outputs.file("group-report", filename="groups.json").write_json(groups)
        tree = SuperlevelMergeTree().fit(np.array([3.0, 1.0, 3.0, 2.0]), np.array([[0, 1], [1, 2]]))
        tree_file = self.outputs.file("merge-tree", filename="tree.json")
        tree_file.write_json(tree.to_dict())
        loaded = MergeTree.load(tree_file.path)
        return {
            "completed_epochs": completed,
            "accepted_validation_loss": jtt.score,
            "components": [part.tolist() for part in loaded.components_at(2.0)],
        }

    def train_torch(self) -> int:
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
        shuffle = torch.Generator().manual_seed(self.seed or 1)
        checkpoint = TorchCheckpoint(self.checkpoints)
        recovered = checkpoint.restore_latest(
            model=model, optimizer=optimizer, scheduler=scheduler, generators={"shuffle": shuffle}
        )
        start = 0 if recovered is None else recovered.completed_epochs
        best = float("inf") if recovered is None else recovered.application["best"]
        train = torch.arange(6.0).reshape(-1, 1) / 6
        validation = torch.tensor([[0.15], [0.75]])
        for epoch in range(start, 3):
            x = train[torch.randperm(len(train), generator=shuffle)]
            optimizer.zero_grad()
            (model(x) - x).square().mean().backward()
            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                score = (model(validation) - validation).square().mean().item()
            if score < best:
                checkpoint.save_best(epoch + 1, model=model)
                best = score
            checkpoint.save_latest(
                epoch + 1,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                generators={"shuffle": shuffle},
                application={"best": best},
            )
        checkpoint.restore_best(model=model)
        return 3
