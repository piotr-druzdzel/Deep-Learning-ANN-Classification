"""The experiments. Each writes its numbers to ``results/`` as JSON, so that every figure and
every number of the README can be traced. All of them together take a few minutes on a laptop.

1. ``labels``     which number meant malignant in the CSV of 2020
2. ``replay``     the 2020 split and recipe again, with thirty different starting weights
3. ``lottery``    the same recipe on two hundred different splits of the patients
4. ``compare``    ten models, from "always benign" to the network, on the same folds
5. ``decisions``  thresholds, calibration and the tumours that every model gets wrong
6. ``features``   what one feature can do, and which groups of features are needed
7. ``learning``   how many patients it takes
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from cancer_ann import evaluate, models, network
from cancer_ann.data import FEATURES, LEGACY_CSV, MEASUREMENTS, Tumours, check_legacy_labels

Log = Callable[[str], None]
EXPERIMENTS = ("labels", "replay", "lottery", "compare", "decisions", "features", "learning")
# The models that are serious contenders: everything but the two baselines.
CONTENDERS = tuple(name for name in models.TITLES if name not in {"always_benign", "one_question"})
# What the 2020 notebook printed for its test set of 114 patients, with the classes named as
# the original file names them: 43 malignant (42 found, 1 missed), 71 benign (69 cleared).
REPORTED_2020 = {"n": 114, "malignant": 43, "benign": 71, "missed": 1, "false_alarms": 2}


def _plain(value: Any) -> Any:
    """Plain Python values, floats cut to six decimals: stable, readable JSON."""
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        return round(float(value), 6)
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple | np.ndarray):
        return [_plain(item) for item in value]
    return value


def write_result(results: Path, name: str, payload: dict[str, Any]) -> None:
    results.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_plain(payload), indent=2, ensure_ascii=False) + "\n"
    (results / f"{name}.json").write_text(text, encoding="utf-8")


def read_result(results: Path, name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((results / f"{name}.json").read_text(encoding="utf-8"))
    return data


def _spread(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(array.mean()),
        "sd": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "min": float(array.min()),
        "max": float(array.max()),
    }


def split_2020(tumours: Tumours, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The rows of the training, validation and test parts, drawn as the notebook drew them.

    60% for training, 20% to decide when to stop, 20% for the test: two calls of
    ``train_test_split`` with the same seed, and no stratification.
    """
    rows = np.arange(len(tumours))
    rest, test = train_test_split(rows, test_size=0.2, random_state=seed)
    train, validation = train_test_split(rest, test_size=0.25, random_state=seed)
    return train, validation, test


def _train_2020(
    tumours: Tumours, parts: tuple[np.ndarray, np.ndarray, np.ndarray], seed: int
) -> tuple[network.Training, np.ndarray, MinMaxScaler]:
    """The notebook's recipe on one split: scaling fitted on the training part only."""
    train, validation, test = parts
    x, y = tumours.x, tumours.y
    scaler = MinMaxScaler().fit(x[train])
    training = network.train(
        scaler.transform(x[train]),
        y[train],
        scaler.transform(x[validation]),
        y[validation],
        seed=seed,
    )
    return training, scaler.transform(x[test]), scaler


# 1 ─────────────────────────────────────────────────────────────────────────────────────────


def labels(tumours: Tumours, results: Path, log: Log = print) -> dict[str, Any]:
    """Which number meant malignant in the CSV that the 2020 notebook read?"""
    legacy = pd.read_csv(LEGACY_CSV)
    payload = check_legacy_labels(tumours, legacy)
    by_value = {
        str(value): {
            "tumours": int((legacy["benign_0__mal_1"] == value).sum()),
            "mean_radius": float(
                legacy.loc[legacy["benign_0__mal_1"] == value, "mean radius"].mean()
            ),
            "mean_worst_area": float(
                legacy.loc[legacy["benign_0__mal_1"] == value, "worst area"].mean()
            ),
        }
        for value in (0, 1)
    }
    payload["by_value"] = by_value
    # The notebook drew this as a bar chart: how each feature goes with the label column.
    strongest = ("worst concave points", "worst perimeter", "worst radius", "mean radius")
    payload["correlation_with_the_label_column"] = {
        name: float(legacy[name].corr(legacy["benign_0__mal_1"])) for name in strongest
    }
    payload["reported_2020"] = REPORTED_2020 | {
        "accuracy": 1
        - (REPORTED_2020["missed"] + REPORTED_2020["false_alarms"]) / REPORTED_2020["n"],
        "accuracy_ci": list(evaluate.wilson_interval(111, 114)),
        "sensitivity_ci": list(evaluate.wilson_interval(42, 43)),
    }
    write_result(results, "labels", payload)
    log(f"labels: the column name is right: {payload['column_name_is_right']}")
    return payload


# 2 ─────────────────────────────────────────────────────────────────────────────────────────


def replay(tumours: Tumours, results: Path, log: Log = print, *, seeds: int = 30) -> dict[str, Any]:
    """The 2020 split and recipe again: only the random starting weights differ between runs."""
    parts = split_2020(tumours)
    truth = tumours.y[parts[2]]
    runs: list[dict[str, Any]] = []
    for seed in range(seeds):
        training, x_test, _ = _train_2020(tumours, parts, seed)
        last = evaluate.scores(truth, network.predict(training.model, x_test))
        best = evaluate.scores(truth, network.predict(training.best_model(), x_test))
        runs.append(
            {
                "seed": seed,
                "best_epoch": training.best_epoch,
                "last_epoch": training.last_epoch,
                "last": {key: last[key] for key in ("accuracy", "missed", "false_alarms", "brier")},
                "best": {key: best[key] for key in ("accuracy", "missed", "false_alarms", "brier")},
            }
        )
        if seed == 0:
            folder = results / "curves"
            folder.mkdir(parents=True, exist_ok=True)
            training.history.to_csv(folder / "replay_seed0.csv", index=False, float_format="%.6f")
    wrong = [run["last"]["missed"] + run["last"]["false_alarms"] for run in runs]
    payload: dict[str, Any] = {
        "split": {"train": len(parts[0]), "validation": len(parts[1]), "test": len(parts[2])},
        "test": {"malignant": int(truth.sum()), "benign": int((1 - truth).sum())},
        "seeds": seeds,
        "accuracy": _spread([run["last"]["accuracy"] for run in runs]),
        "accuracy_best_weights": _spread([run["best"]["accuracy"] for run in runs]),
        "wrong": {
            "min": min(wrong),
            "max": max(wrong),
            "counts": pd.Series(wrong).value_counts().sort_index().to_dict(),
        },
        "missed": _spread([run["last"]["missed"] for run in runs]),
        "false_alarms": _spread([run["last"]["false_alarms"] for run in runs]),
        "best_epoch": _spread([run["best_epoch"] for run in runs]),
        "last_epoch": _spread([run["last_epoch"] for run in runs]),
        "brier_last_weights": _spread([run["last"]["brier"] for run in runs]),
        "brier_best_weights": _spread([run["best"]["brier"] for run in runs]),
        "runs": runs,
    }
    write_result(results, "replay", payload)
    log(
        f"replay: accuracy {payload['accuracy']['min']:.3f} to {payload['accuracy']['max']:.3f} "
        f"over {seeds} starting weights (mean {payload['accuracy']['mean']:.3f})"
    )
    return payload


# 3 ─────────────────────────────────────────────────────────────────────────────────────────


def lottery(
    tumours: Tumours, results: Path, log: Log = print, *, splits: int = 200
) -> dict[str, Any]:
    """The same recipe on many splits of the same patients, next to a logistic regression."""
    x, y = tumours.x, tumours.y
    rows = []
    for seed in range(splits):
        parts = split_2020(tumours, seed)
        train, validation, test = parts
        training, x_test, _ = _train_2020(tumours, parts, seed)
        net = evaluate.scores(y[test], network.predict(training.model, x_test))
        fitted = models.logistic().fit(
            x[np.concatenate([train, validation])], y[np.concatenate([train, validation])]
        )
        simple = evaluate.scores(y[test], fitted.predict_proba(x[test])[:, 1])
        rows.append(
            {
                "split": seed,
                "malignant_in_test": int(y[test].sum()),
                "network_accuracy": net["accuracy"],
                "network_missed": net["missed"],
                "network_false_alarms": net["false_alarms"],
                "logistic_accuracy": simple["accuracy"],
                "logistic_missed": simple["missed"],
                "logistic_false_alarms": simple["false_alarms"],
            }
        )
    table = pd.DataFrame(rows)
    folder = results / "curves"
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / "lottery.csv", index=False, float_format="%.6f")
    difference = table["network_accuracy"] - table["logistic_accuracy"]
    quantiles = table["network_accuracy"].quantile([0.025, 0.5, 0.975])
    payload: dict[str, Any] = {
        "splits": splits,
        "test_size": len(split_2020(tumours)[2]),
        "network_accuracy": _spread(table["network_accuracy"].tolist())
        | {
            "q025": float(quantiles.loc[0.025]),
            "median": float(quantiles.loc[0.5]),
            "q975": float(quantiles.loc[0.975]),
        },
        "logistic_accuracy": _spread(table["logistic_accuracy"].tolist()),
        "network_missed": _spread(table["network_missed"].tolist()),
        "logistic_missed": _spread(table["logistic_missed"].tolist()),
        "network_better": int((difference > 0).sum()),
        "same": int((difference == 0).sum()),
        "logistic_better": int((difference < 0).sum()),
        "at_least_as_good_as_2020": int((table["network_accuracy"] >= 111 / 114 - 1e-9).sum()),
    }
    write_result(results, "lottery", payload)
    log(
        f"lottery: network accuracy {payload['network_accuracy']['min']:.3f} to "
        f"{payload['network_accuracy']['max']:.3f} over {splits} splits"
    )
    return payload


# 4 ─────────────────────────────────────────────────────────────────────────────────────────


def compare(
    tumours: Tumours, results: Path, log: Log = print, *, repeats: int = 10, folds: int = 10
) -> dict[str, Any]:
    """Ten models on the same folds: ``repeats`` times ``folds``-fold cross-validation."""
    predictions = evaluate.out_of_fold(
        models.zoo(), tumours.x, tumours.y, repeats=repeats, folds=folds, seed=0, log=log
    )
    folder = results / "predictions"
    folder.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(folder / "compare.csv", index=False, float_format="%.5f")
    return summarise_compare(results, log)


def summarise_compare(results: Path, log: Log = print) -> dict[str, Any]:
    """The summary of the comparison, computed from its saved predictions."""
    predictions = pd.read_csv(results / "predictions" / "compare.csv")
    summary = {name: evaluate.summarise(predictions, name) for name in models.TITLES}
    reference = "logistic"
    accuracy = {
        name: np.array(
            [
                evaluate.scores(rows["truth"].to_numpy(), rows[name].to_numpy())["accuracy"]
                for _, rows in predictions.groupby("repeat")
            ]
        )
        for name in models.TITLES
    }
    for name in models.TITLES:
        difference = accuracy[name] - accuracy[reference]
        summary[name]["against_logistic"] = {
            "mean_difference": float(difference.mean()),
            "repeats_better": int((difference > 0).sum()),
            "repeats_worse": int((difference < 0).sum()),
        }
    payload = {
        "repeats": int(predictions["repeat"].nunique()),
        "folds": int(predictions["fold"].nunique()),
        "tumours": int(predictions["sample"].nunique()),
        "models": summary,
    }
    write_result(results, "compare", payload)
    for name in models.TITLES:
        log(f"compare: {name:14s} accuracy {summary[name]['accuracy']['mean']:.4f}")
    return payload


# 5 ─────────────────────────────────────────────────────────────────────────────────────────


def decisions(tumours: Tumours, results: Path, log: Log = print) -> dict[str, Any]:
    """Thresholds, calibration and hard cases, all from the predictions of ``compare``."""
    predictions = pd.read_csv(results / "predictions" / "compare.csv")
    truth = predictions["truth"].to_numpy().astype(bool)
    repeats = predictions["repeat"].nunique()
    malignant, benign = int(tumours.malignant.sum()), int((~tumours.malignant).sum())

    thresholds: dict[str, Any] = {}
    for name in ("logistic", "network_2020", "network_best"):
        probability = predictions[name].to_numpy()

        def at(cut: float, probability: np.ndarray = probability) -> dict[str, float]:
            """Malignant tumours missed and benign ones flagged at a threshold, per repeat."""
            return {
                "threshold": float(cut),
                "missed": float((truth & (probability < cut)).sum() / repeats),
                "false_alarms": float((~truth & (probability >= cut)).sum() / repeats),
            }

        # The highest threshold that still catches 99 of 100 malignant tumours.
        ranked = np.sort(probability[truth])
        careful = float(ranked[int(np.floor(0.01 * len(ranked)))])
        cuts = np.unique(np.quantile(probability, np.linspace(0, 1, 201)))
        points = [at(cut) for cut in cuts]
        thresholds[name] = {
            "at_half": at(0.5),
            "careful": at(careful),
            "curve": {
                key: [point[key] for point in points]
                for key in ("threshold", "missed", "false_alarms")
            },
        }

    calibration: dict[str, Any] = {}
    edges = np.linspace(0, 1, 11)
    for name in ("logistic", "network_2020", "network_best"):
        probability = predictions[name].to_numpy()
        wrong = (probability >= 0.5) != truth
        sure = (probability >= 0.99) | (probability <= 0.01)
        bins = np.clip(np.digitize(probability, edges) - 1, 0, 9)
        calibration[name] = {
            "brier": float(np.mean((probability - truth) ** 2)),
            "sure_share": float(sure.mean()),
            "wrong_per_repeat": float(wrong.sum() / repeats),
            "wrong_and_sure_per_repeat": float((wrong & sure).sum() / repeats),
            "bins": [
                {
                    "from": float(edges[index]),
                    "to": float(edges[index + 1]),
                    "n": int((bins == index).sum()),
                    "predicted": float(probability[bins == index].mean())
                    if (bins == index).any()
                    else None,
                    "observed": float(truth[bins == index].mean())
                    if (bins == index).any()
                    else None,
                }
                for index in range(10)
            ],
        }

    # How often each tumour is got wrong, model by model: the share of the repeats.
    wrong_share = pd.DataFrame(
        {
            name: ((predictions[name] >= 0.5) != (predictions["truth"] == 1))
            .groupby(predictions["sample"])
            .mean()
            for name in CONTENDERS
        }
    )
    usually_wrong = wrong_share > 0.5
    benign_features = tumours.features[~tumours.malignant]
    failing = usually_wrong.sum(axis=1)
    hard = failing[failing > 0].sort_values(ascending=False)
    payload: dict[str, Any] = {
        "repeats": repeats,
        "malignant": malignant,
        "benign": benign,
        "thresholds": thresholds,
        "calibration": calibration,
        "hard": {
            "contenders": len(CONTENDERS),
            "wrong_for_at_least_one": int((failing > 0).sum()),
            "wrong_for_most": int((failing > len(CONTENDERS) / 2).sum()),
            "wrong_for_all": int((failing == len(CONTENDERS)).sum()),
            "never_wrong_for_any": int((wrong_share.max(axis=1) == 0).sum()),
            "wrong_per_model": {name: int(usually_wrong[name].sum()) for name in CONTENDERS},
            "tumours": [
                {
                    "sample": sample,
                    "id": int(tumours.ids[sample]),
                    "malignant": bool(tumours.malignant[sample]),
                    "models_usually_wrong": int(count),
                    # Where it would rank among the benign tumours: 50 is the benign median.
                    "percentile_among_benign": {
                        name: float(
                            (benign_features[name] < tumours.features[name].iloc[sample]).mean()
                            * 100
                        )
                        for name in ("worst perimeter", "worst area", "worst concave points")
                    },
                }
                for sample, count in zip(
                    hard.index.astype(int).tolist(), hard.tolist(), strict=True
                )
            ],
        },
    }
    write_result(results, "decisions", payload)
    log(
        f"decisions: {payload['hard']['wrong_for_all']} tumours are wrong for all "
        f"{len(CONTENDERS)} contenders, {payload['hard']['wrong_for_at_least_one']} for at least one"
    )
    return payload


# 6 ─────────────────────────────────────────────────────────────────────────────────────────


def features(
    tumours: Tumours, results: Path, log: Log = print, *, repeats: int = 10, folds: int = 10
) -> dict[str, Any]:
    """What a single feature can do, and what groups of features add."""
    x, y = tumours.x, tumours.y
    alone = {}
    for index, name in enumerate(FEATURES):
        value = float(roc_auc_score(y, x[:, index]))
        alone[name] = {"auc": max(value, 1 - value), "higher_means_malignant": value >= 0.5}
    correlation = tumours.features.corr().to_numpy()
    upper = np.triu_indices(len(FEATURES), k=1)
    groups = {
        "plane_1995": models.PLANE_1995,
        "mean": tuple(f"mean {name}" for name in MEASUREMENTS),
        "error": tuple(f"{name} error" for name in MEASUREMENTS),
        "worst": tuple(f"worst {name}" for name in MEASUREMENTS),
        "size": tuple(
            f"{kind} {name}"
            for kind in ("mean", "worst")
            for name in ("radius", "perimeter", "area")
        ),
        "all": FEATURES,
    }
    contenders = {name: models.logistic(*names) for name, names in groups.items()}
    # The documentation of the data says that one plane separates all 569 tumours. A logistic
    # regression with next to no regularisation finds such a plane, if there is one.
    unrestrained = make_pipeline(StandardScaler(), LogisticRegression(alpha=1e-8, max_iter=200_000))
    wrong_on_its_own_data = int((unrestrained.fit(x, y).predict(x) != y).sum())
    predictions = evaluate.out_of_fold(contenders, x, y, repeats=repeats, folds=folds, seed=0)
    payload = {
        "alone": alone,
        "a_plane_separates_all_tumours": wrong_on_its_own_data == 0,
        "pairs": len(upper[0]),
        "pairs_correlated_above_0.9": int((np.abs(correlation[upper]) > 0.9).sum()),
        "radius_perimeter_correlation": float(
            tumours.features["mean radius"].corr(tumours.features["mean perimeter"])
        ),
        "radius_area_correlation": float(
            tumours.features["mean radius"].corr(tumours.features["mean area"])
        ),
        "groups": {
            name: {"features": len(groups[name])} | evaluate.summarise(predictions, name)
            for name in groups
        },
    }
    write_result(results, "features", payload)
    best = max(alone, key=lambda name: alone[name]["auc"])
    log(f"features: best single feature {best} (AUC {alone[best]['auc']:.3f})")
    return payload


# 7 ─────────────────────────────────────────────────────────────────────────────────────────


def learning(
    tumours: Tumours,
    results: Path,
    log: Log = print,
    *,
    sizes: tuple[int, ...] = (20, 40, 80, 160, 320, 455),
    draws: int = 30,
) -> dict[str, Any]:
    """Accuracy on 114 held-out patients after training on 20, 40, ... 455 others."""
    x, y = tumours.x, tumours.y
    curve: dict[str, Any] = {}
    for size in sizes:
        splitter = StratifiedShuffleSplit(
            n_splits=draws, train_size=size, test_size=114, random_state=size
        )
        scores: dict[str, list[float]] = {"logistic": [], "network_best": []}
        for draw, (train, test) in enumerate(splitter.split(x, y)):
            for name, model in (
                ("logistic", models.logistic()),
                ("network_best", models.network(draw, restore_best=True)),
            ):
                fitted = model.fit(x[train], y[train])
                scores[name].append(
                    evaluate.scores(y[test], fitted.predict_proba(x[test])[:, 1])["accuracy"]
                )
        curve[str(size)] = {name: _spread(values) for name, values in scores.items()}
        log(f"learning: {size} patients, logistic {curve[str(size)]['logistic']['mean']:.3f}")
    payload = {"draws": draws, "test_size": 114, "sizes": list(sizes), "curve": curve}
    write_result(results, "learning", payload)
    return payload
