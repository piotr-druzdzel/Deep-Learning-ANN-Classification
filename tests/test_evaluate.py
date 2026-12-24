from __future__ import annotations

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from cancer_ann import evaluate


def test_a_perfect_score_on_forty_three_patients_is_compatible_with_ninety_two_percent() -> None:
    low, high = evaluate.wilson_interval(43, 43)

    assert low == pytest.approx(0.918, abs=1e-3)
    assert high == pytest.approx(1.0)


@pytest.mark.parametrize(("successes", "trials"), [(1, 0), (-1, 10), (11, 10)])
def test_an_impossible_proportion_is_rejected(successes: int, trials: int) -> None:
    with pytest.raises(ValueError):
        evaluate.wilson_interval(successes, trials)


def test_missed_cancers_and_false_alarms_are_counted_separately() -> None:
    truth = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    probability = np.array([0.9, 0.8, 0.6, 0.2, 0.1, 0.1, 0.3, 0.4, 0.7, 0.55])

    result = evaluate.scores(truth, probability)

    assert (result["missed"], result["false_alarms"]) == (1, 2)
    assert result["sensitivity"] == pytest.approx(3 / 4)
    assert result["specificity"] == pytest.approx(4 / 6)
    assert result["accuracy"] == pytest.approx(7 / 10)
    assert evaluate.scores(truth, probability, threshold=0.15)["missed"] == 0


def test_scores_of_one_class_have_no_auc() -> None:
    result = evaluate.scores(np.zeros(5), np.array([0.1, 0.2, 0.6, 0.3, 0.4]))

    assert "auc" not in result and "sensitivity" not in result
    assert result["false_alarms"] == 1


def test_every_tumour_is_predicted_once_per_repeat_on_shared_folds() -> None:
    rng = np.random.default_rng(0)
    y = np.arange(120) % 2
    x = rng.normal(size=(120, 4)) + y[:, None]
    models = evaluate.fit_each(
        {"guess": DummyClassifier(strategy="prior"), "line": LogisticRegression()}
    )

    table = evaluate.out_of_fold(models, x, y, repeats=3, folds=5, seed=1)

    assert len(table) == 3 * 120
    assert list(table.columns) == ["repeat", "fold", "sample", "truth", "guess", "line"]
    for _, rows in table.groupby("repeat"):
        assert sorted(rows["sample"]) == list(range(120))
        assert (rows["truth"].to_numpy() == y[rows["sample"].to_numpy()]).all()
    assert table.equals(evaluate.out_of_fold(models, x, y, repeats=3, folds=5, seed=1))
    assert not table["fold"].equals(
        evaluate.out_of_fold(models, x, y, repeats=3, folds=5, seed=2)["fold"]
    )


def test_the_summary_is_the_mean_and_spread_over_the_repeats() -> None:
    rng = np.random.default_rng(0)
    y = np.arange(100) % 2
    x = rng.normal(size=(100, 3)) + 2 * y[:, None]
    line = evaluate.fit_each({"line": LogisticRegression()})
    table = evaluate.out_of_fold(line, x, y, repeats=4, folds=5, seed=0)

    summary = evaluate.summarise(table, "line")

    assert (summary["seeds"], summary["repeats"], summary["runs"]) == (1, 4, 4)
    accuracy = summary["accuracy"]
    assert accuracy["min"] <= accuracy["mean"] <= accuracy["max"]
    assert summary["missed"]["mean"] + summary["false_alarms"]["mean"] == pytest.approx(
        (1 - accuracy["mean"]) * 100
    )


def test_a_model_with_training_seeds_has_one_run_per_seed_and_repeat() -> None:
    rng = np.random.default_rng(0)
    y = np.arange(100) % 2
    x = rng.normal(size=(100, 3)) + 2 * y[:, None]
    table = evaluate.out_of_fold(
        evaluate.fit_each({"net_s0": LogisticRegression(), "net_s1": LogisticRegression(alpha=9)}),
        x,
        y,
        repeats=3,
        folds=5,
    )

    summary = evaluate.summarise(table, "net")

    assert evaluate.columns(table, "net") == ["net_s0", "net_s1"]
    assert evaluate.columns(table.rename(columns={"net_s0": "net"}), "net") == ["net"]
    assert (summary["seeds"], summary["repeats"], summary["runs"]) == (2, 3, 6)
    with pytest.raises(KeyError):
        evaluate.columns(table, "forest")


def test_work_is_shared_out_and_comes_back_in_order() -> None:
    assert evaluate.each(pow, [(number, 2) for number in range(20)]) == [
        number**2 for number in range(20)
    ]
