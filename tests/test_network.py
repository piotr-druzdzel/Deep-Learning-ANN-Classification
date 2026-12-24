from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from sklearn.base import clone

from cancer_ann import network
from cancer_ann.network import RECIPE_2020


def blobs(count: int, seed: int, gap: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    """Two clouds of points in ten dimensions, ``gap`` apart along the first one."""
    rng = np.random.default_rng(seed)
    y = np.arange(count) % 2
    x = rng.normal(size=(count, 10))
    x[:, 0] += gap * y
    return x, y


def test_the_2020_network_has_1771_weights() -> None:
    model = network.Network(30, RECIPE_2020)

    assert sum(parameter.numel() for parameter in model.parameters()) == 1771


def test_training_learns_and_reports_every_epoch() -> None:
    recipe = replace(RECIPE_2020, epochs=40, patience=40)

    training = network.train(*blobs(200, 0), *blobs(80, 1), recipe, seed=0)
    x_test, y_test = blobs(100, 2)

    assert list(training.history.columns) == [
        "epoch",
        "loss",
        "accuracy",
        "val_loss",
        "val_accuracy",
    ]
    assert len(training.history) == training.last_epoch == 40
    assert training.history["loss"].iloc[-1] < training.history["loss"].iloc[0]
    assert ((network.predict(training.model, x_test) >= 0.5) == y_test).mean() > 0.9


def test_training_stops_patience_epochs_after_the_best_one() -> None:
    recipe = replace(RECIPE_2020, epochs=500, patience=5)

    training = network.train(*blobs(200, 0), *blobs(80, 1), recipe, seed=0)

    assert training.last_epoch < 500
    assert training.last_epoch - training.best_epoch == 5
    assert int(training.history["val_loss"].to_numpy().argmin()) + 1 == training.best_epoch


def test_the_last_weights_are_kept_unless_the_recipe_asks_for_the_best() -> None:
    """Keras' EarlyStopping behaves like this, and the 2020 notebook did not ask."""
    x, y = blobs(200, 0, gap=1.0)
    x_val, y_val = blobs(80, 1, gap=1.0)
    recipe = replace(RECIPE_2020, epochs=300, patience=40, dropout=0.0)

    as_in_2020 = network.train(x, y, x_val, y_val, recipe, seed=0)
    restored = network.train(x, y, x_val, y_val, replace(recipe, restore_best=True), seed=0)

    def validation_loss(model: network.Network) -> float:
        p = np.clip(network.predict(model, x_val), 1e-7, 1 - 1e-7)
        return float(-np.mean(y_val * np.log(p) + (1 - y_val) * np.log(1 - p)))

    best = as_in_2020.history["val_loss"].min()
    assert validation_loss(restored.model) == pytest.approx(best, abs=1e-5)
    assert validation_loss(as_in_2020.best_model()) == pytest.approx(best, abs=1e-5)
    assert validation_loss(as_in_2020.model) > best  # 40 epochs later it is worse


def test_the_same_seed_gives_the_same_network() -> None:
    recipe = replace(RECIPE_2020, epochs=15, patience=15)
    x, y = blobs(120, 0)

    first = network.train(x, y, *blobs(40, 1), recipe, seed=3)
    again = network.train(x, y, *blobs(40, 1), recipe, seed=3)
    other = network.train(x, y, *blobs(40, 1), recipe, seed=4)

    assert first.history.equals(again.history)
    assert not first.history.equals(other.history)


def test_the_classifier_scales_with_the_rows_its_weights_are_fitted_on() -> None:
    """As in 2020: the rows that decide when to stop take no part in the scaling."""
    x, y = blobs(160, 0)
    estimator = network.NetworkClassifier(replace(RECIPE_2020, epochs=30, patience=30), seed=1)

    fitted = clone(estimator).fit(x, y)
    in_other_units = clone(estimator).fit(x * 4, y)

    assert fitted.scaler_.n_samples_seen_ == 120  # three quarters of 160
    assert np.array_equal(fitted.predict_proba(x), in_other_units.predict_proba(x * 4))


def test_one_training_answers_with_the_last_weights_or_with_the_best() -> None:
    x, y = blobs(160, 0, gap=1.0)
    recipe = replace(RECIPE_2020, epochs=300, patience=40, dropout=0.0)
    fitted = network.NetworkClassifier(recipe, seed=0).fit(x, y)
    scaled = fitted.scaler_.transform(x)

    last, best = fitted.predict_proba(x)[:, 1], fitted.predict_proba(x, best=True)[:, 1]

    assert fitted.training_.last_epoch > fitted.training_.best_epoch
    assert np.array_equal(last, network.predict(fitted.training_.model, scaled))
    assert np.array_equal(best, network.predict(fitted.training_.best_model(), scaled))
    assert not np.array_equal(last, best)


def test_the_classifier_behaves_like_a_scikit_learn_estimator() -> None:
    x, y = blobs(160, 0)
    estimator = network.NetworkClassifier(replace(RECIPE_2020, epochs=200, patience=200), seed=1)

    fitted = clone(estimator).fit(x, y)
    probabilities = fitted.predict_proba(x[:7])

    assert probabilities.shape == (7, 2)
    assert probabilities.sum(axis=1) == pytest.approx(np.ones(7))
    assert set(fitted.predict(x)) <= {0, 1}
    assert list(fitted.classes_) == [0, 1]
    assert (fitted.predict(x) == y).mean() > 0.9
