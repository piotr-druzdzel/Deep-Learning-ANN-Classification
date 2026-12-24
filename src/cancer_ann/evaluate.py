"""Scores that say what a patient would want to know, and how far to trust them."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

# Given a training part and the features of a test part: the probability of "malignant" for
# every test row, under one name per model (or per model and training seed).
Predict = Callable[[np.ndarray, np.ndarray, np.ndarray], dict[str, np.ndarray]]


def wilson_interval(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    """Confidence interval of a proportion (Wilson score). Stays inside 0..1 at the extremes."""
    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError("need 0 <= successes <= trials and trials > 0")
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    share = successes / trials
    centre = (share + z * z / (2 * trials)) / (1 + z * z / trials)
    half = (
        z * np.sqrt(share * (1 - share) / trials + z * z / (4 * trials**2)) / (1 + z * z / trials)
    )
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def scores(truth: np.ndarray, probability: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    """What a set of predictions is worth. ``truth`` is 1 for malignant.

    ``missed`` counts the malignant tumours called benign: the mistake that costs most.
    ``false_alarms`` counts the benign ones called malignant.
    """
    truth = np.asarray(truth).astype(bool)
    probability = np.asarray(probability, dtype=float)
    called = probability >= threshold
    missed = int((truth & ~called).sum())
    false_alarms = int((~truth & called).sum())
    malignant, benign = int(truth.sum()), int((~truth).sum())
    result: dict[str, Any] = {
        "n": len(truth),
        "malignant": malignant,
        "benign": benign,
        "missed": missed,
        "false_alarms": false_alarms,
        "accuracy": 1 - (missed + false_alarms) / len(truth),
        "brier": float(np.mean((probability - truth) ** 2)),
    }
    if malignant:
        result["sensitivity"] = 1 - missed / malignant
    if benign:
        result["specificity"] = 1 - false_alarms / benign
    if malignant and benign:
        result["auc"] = float(roc_auc_score(truth, probability))
    return result


def each(function: Callable[..., Any], arguments: list[tuple[Any, ...]]) -> list[Any]:
    """Call ``function`` once for every tuple of arguments, on all processor cores.

    The results come back in the order of the arguments, and every call brings its own seed,
    so the numbers do not depend on how many cores there are.
    """
    results: list[Any] = Parallel(n_jobs=-1)(delayed(function)(*given) for given in arguments)
    return results


def fit_each(models: Mapping[str, Any]) -> Predict:
    """Fit a fresh copy of every model on the training part and ask it about the test part."""

    def predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> dict[str, Any]:
        return {
            name: clone(model).fit(x_train, y_train).predict_proba(x_test)[:, 1]
            for name, model in models.items()
        }

    return predict


def _fold(
    predict: Predict, x: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray
) -> pd.DataFrame:
    part = pd.DataFrame({"sample": test, "truth": y[test]})
    for name, probability in predict(x[train], y[train], x[test]).items():
        part[name] = probability
    return part


def out_of_fold(
    predict: Predict,
    x: np.ndarray,
    y: np.ndarray,
    *,
    repeats: int = 10,
    folds: int = 10,
    seed: int = 0,
) -> pd.DataFrame:
    """Repeated stratified cross-validation: every tumour is predicted once per repeat.

    Returns one row per repeat and tumour: ``repeat``, ``fold``, ``sample``, ``truth`` and the
    probabilities of "malignant" that ``predict`` gave without having seen that tumour. All
    models get the same folds, so they can be compared tumour by tumour.
    """
    splitter = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
    parts = each(_fold, [(predict, x, y, train, test) for train, test in splitter.split(x, y)])
    for number, part in enumerate(parts):
        part.insert(0, "repeat", number // folds)
        part.insert(1, "fold", number % folds)
    table: pd.DataFrame = pd.concat(parts, ignore_index=True)
    return table.sort_values(["repeat", "sample"], ignore_index=True)


def columns(predictions: pd.DataFrame, model: str) -> list[str]:
    """The columns with a model's predictions: one, or one for each of its training seeds."""
    if model in predictions.columns:
        return [model]
    start = f"{model}_s"
    found = [
        str(name)
        for name in predictions.columns
        if str(name).startswith(start) and str(name)[len(start) :].isdigit()
    ]
    if not found:
        raise KeyError(model)
    return found


def summarise(predictions: pd.DataFrame, model: str) -> dict[str, Any]:
    """Mean and spread of a model's scores over its runs.

    A run is one repeat of the cross-validation with one training seed. It covers every tumour
    once. A model without seeds has as many runs as there are repeats.
    """
    names = columns(predictions, model)
    runs = [
        scores(rows["truth"].to_numpy(), rows[name].to_numpy())
        for name in names
        for _, rows in predictions.groupby("repeat")
    ]
    result: dict[str, Any] = {
        "seeds": len(names),
        "repeats": len(runs) // len(names),
        "runs": len(runs),
    }
    for key in ("accuracy", "sensitivity", "specificity", "auc", "brier", "missed", "false_alarms"):
        values = [float(run[key]) for run in runs]
        result[key] = {
            "mean": float(np.mean(values)),
            "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }
    return result
