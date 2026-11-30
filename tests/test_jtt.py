"""Behavioral tests for restart and continuation from exact first-stage evidence."""

import pytest

from lambdaforge.training.orchestration import just_train_twice


@pytest.mark.parametrize("start_from", ["initial", "best"])
def test_start_policy_keeps_the_same_training_errors_and_weights(start_from):
    initial = {"epoch": 0, "weight": 1.0}
    best = {"epoch": 3, "weight": 0.75}
    last = {"epoch": 5, "weight": 0.25}
    actions = []

    def fit(weights):
        actions.append(("fit", dict(weights)))
        assert dict(weights) == dict.fromkeys(("a", "b", "c"), 1.0)
        return best  # Selected on inner validation, not the final epoch.

    def scan(model, ids):
        assert model is best and model is not last
        return dict(zip(ids, [True, False, None], strict=True))

    def refit(weights):
        actions.append(("initial", dict(weights)))
        return {**initial, "epoch": 2}

    def continue_fit(model, weights):
        assert model is best
        actions.append(("best", dict(weights)))
        model["epoch"] += 2
        return model

    result = just_train_twice(
        ["b", "a", "c"],
        fit=fit,
        refit=refit,
        continue_fit=continue_fit,
        scan=scan,
        error_weight=3,
        start_from=start_from,
    )
    assert result.start_from == start_from and result.second_fit
    assert result.error_members == ("a",) and result.population_size == 3
    assert actions[1:] == [(start_from, {"a": 1.5, "b": 0.5, "c": 1.0})]
    if start_from == "best":
        assert result.model is best and result.model == {"epoch": 5, "weight": 0.75}
    else:
        assert result.model is not best and result.model == {"epoch": 2, "weight": 1.0}


@pytest.mark.parametrize("error", [False, True, None])
def test_best_does_not_continue_when_there_is_no_differentiated_weighting(error):
    baseline = object()
    result = just_train_twice(
        ["a", "b"],
        fit=lambda _: baseline,
        scan=lambda _, ids: dict.fromkeys(ids, error),
        continue_fit=lambda *_: pytest.fail("no differentiated weights"),
        error_weight=2,
        start_from="best",
    )
    assert result.model is baseline and not result.second_fit and result.start_from == "best"


def test_invalid_policy_or_missing_continuation_fails_before_fit():
    def fit(_):
        pytest.fail("invalid policy must fail before training")

    for policy, match in [("last", "start_from"), ("best", "requires a continue_fit")]:
        with pytest.raises(ValueError, match=match):
            just_train_twice(["a"], fit=fit, scan=lambda *_: {}, error_weight=3, start_from=policy)


def test_default_initial_mode_preserves_explicit_uniform_refit_and_rejects_model_reuse():
    baseline = object()
    calls = []

    def refit(weights):
        calls.append(dict(weights))
        return object()

    common = {
        "fit": lambda _: baseline,
        "scan": lambda _, ids: dict.fromkeys(ids, False),
        "error_weight": 2,
    }
    result = just_train_twice(["a", "b"], **common, refit=refit)
    assert result.start_from == "initial" and result.second_fit
    assert calls == [{"a": 1.0, "b": 1.0}]
    with pytest.raises(ValueError, match="fresh model"):
        just_train_twice(["a", "b"], **common, refit=lambda _: baseline)
