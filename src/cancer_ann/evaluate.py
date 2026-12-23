"""Scores that say what a patient would want to know, and how far to trust them."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold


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


def out_of_fold(
    models: Mapping[str, Any],
    x: np.ndarray,
    y: np.ndarray,
    *,
    repeats: int = 10,
    folds: int = 10,
    seed: int = 0,
    log: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Repeated stratified cross-validation: every model predicts every tumour once per repeat.

    Returns one row per repeat and tumour: ``repeat``, ``fold``, ``sample``, ``truth`` and, for
    each model, the probability of "malignant" that it gave without having seen that tumour.
    All models get the same folds, so they can be compared tumour by tumour.
    """
    splitter = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
    parts = []
    for number, (train, test) in enumerate(splitter.split(x, y)):
        part = pd.DataFrame(
            {"repeat": number // folds, "fold": number % folds, "sample": test, "truth": y[test]}
        )
        for name, model in models.items():
            fitted = clone(model).fit(x[train], y[train])
            part[name] = fitted.predict_proba(x[test])[:, 1]
        parts.append(part)
        if log and (number + 1) % folds == 0:
            log(f"repeat {number // folds + 1} of {repeats} done")
    table = pd.concat(parts, ignore_index=True)
    return table.sort_values(["repeat", "sample"], ignore_index=True)


def summarise(predictions: pd.DataFrame, model: str) -> dict[str, Any]:
    """Mean and spread of a model's scores over the repeats; each repeat covers every tumour."""
    runs = [
        scores(rows["truth"].to_numpy(), rows[model].to_numpy())
        for _, rows in predictions.groupby("repeat")
    ]
    result: dict[str, Any] = {"repeats": len(runs)}
    for key in ("accuracy", "sensitivity", "specificity", "auc", "brier", "missed", "false_alarms"):
        values = [float(run[key]) for run in runs]
        result[key] = {
            "mean": float(np.mean(values)),
            "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }
    return result
