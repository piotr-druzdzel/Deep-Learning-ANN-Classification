"""The experiments. Each writes its numbers to ``results/`` as JSON, so that every figure and
every number of the README can be traced. All of them together take a few minutes on a laptop.

1. ``labels``     which number meant malignant in the CSV of 2020
2. ``replay``     the 2020 split and recipe again, with thirty different training seeds
3. ``lottery``    the same recipe on two hundred different splits of the patients
4. ``compare``    ten models, from "always benign" to the network, on the same folds
5. ``decisions``  thresholds, calibration and the tumours that every model gets wrong
6. ``features``   what one feature can do, and which groups of features are needed
7. ``learning``   how accuracy grows with the number of patients
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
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
# The models whose mistakes are compared tumour by tumour: all but the two baselines.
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


def _wrong_share(predictions: pd.DataFrame, names: Iterable[str]) -> pd.DataFrame:
    """For every tumour (rows) and model (columns): the share of the repeats it is got wrong in."""
    truth = predictions["truth"] == 1
    return pd.DataFrame(
        {
            name: ((predictions[name] >= 0.5) != truth).groupby(predictions["sample"]).mean()
            for name in names
        }
    )


def _careful_threshold(truth: np.ndarray, probability: np.ndarray, miss: float = 0.01) -> float:
    """The highest threshold that still catches 99 of 100 malignant tumours."""
    ranked = np.sort(probability[truth])
    return float(ranked[int(np.floor(miss * len(ranked)))])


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
    """The 2020 split and recipe again. Only the seed of the training differs between the runs:
    it sets the starting weights, the order of the batches and the dropout."""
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
        f"over {seeds} training seeds (mean {payload['accuracy']['mean']:.3f})"
    )
    return payload


# 3 ─────────────────────────────────────────────────────────────────────────────────────────


def lottery(
    tumours: Tumours, results: Path, log: Log = print, *, splits: int = 200
) -> dict[str, Any]:
    """The same recipe on many splits of the same patients, next to a logistic regression.

    Each split gets its own training seed, so both sources of chance vary together.
    """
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
    wrong = table["network_missed"] + table["network_false_alarms"]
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
        "network_wrong": {
            "min": int(wrong.min()),
            "max": int(wrong.max()),
            "counts": wrong.value_counts().sort_index().to_dict(),
        },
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
    # Eight significant digits: the network gives scores as small as one in a billion, and
    # where a threshold falls among them is one of the questions.
    predictions.to_csv(folder / "compare.csv", index=False, float_format="%.8g")
    return summarise_compare(results, log)


def summarise_compare(results: Path, log: Log = print, *, draws: int = 10_000) -> dict[str, Any]:
    """The summary of the comparison, computed from its saved predictions.

    Every model is set against the logistic regression in three ways: repeat by repeat, tumour
    by tumour, and with an interval for the difference in accuracy. The interval comes from
    drawing the 569 tumours again with replacement, ``draws`` times. The tumours are drawn, not
    the repeats, because the ten repeats are ten looks at the same 569 tumours.
    """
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
    wrong = _wrong_share(predictions, models.TITLES)
    drawn = np.random.default_rng(0).integers(0, len(wrong), size=(draws, len(wrong)))
    for name in models.TITLES:
        difference = accuracy[name] - accuracy[reference]
        # Per tumour: how much more often the logistic regression gets it wrong than this model.
        gain = (wrong[reference] - wrong[name]).to_numpy()
        summary[name]["against_logistic"] = {
            "mean_difference": float(difference.mean()),
            "interval": [
                float(edge) for edge in np.quantile(gain[drawn].mean(axis=1), [0.025, 0.975])
            ],
            "repeats_better": int((difference > 0).sum()),
            "repeats_worse": int((difference < 0).sum()),
            "tumours_better": int((gain > 0).sum()),
            "tumours_worse": int((gain < 0).sum()),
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
    scored = ("logistic", "network_2020", "network_best")

    thresholds: dict[str, Any] = {}
    for name in scored:
        probability = predictions[name].to_numpy()

        def at(cut: float, probability: np.ndarray = probability) -> dict[str, float]:
            """Malignant tumours missed and benign ones flagged at a threshold, per repeat."""
            return {
                "threshold": float(cut),
                "missed": float((truth & (probability < cut)).sum() / repeats),
                "false_alarms": float((~truth & (probability >= cut)).sum() / repeats),
            }

        # The threshold that catches 99 cancers in 100 is set by the two or three cancers that
        # a model scores lowest, so it is found in each repeat separately, and the spread shown.
        by_repeat = []
        for repeat in range(repeats):
            rows = predictions[predictions["repeat"] == repeat]
            is_malignant = rows["truth"].to_numpy().astype(bool)
            score = rows[name].to_numpy()
            cut = _careful_threshold(is_malignant, score)
            by_repeat.append(
                {
                    "repeat": repeat,
                    "threshold": cut,
                    "missed": int((is_malignant & (score < cut)).sum()),
                    "false_alarms": int((~is_malignant & (score >= cut)).sum()),
                }
            )
        alarms = np.array([entry["false_alarms"] for entry in by_repeat])
        cuts = np.unique(np.quantile(probability, np.linspace(0, 1, 201)))
        points = [at(cut) for cut in cuts]
        thresholds[name] = {
            "at_half": at(0.5),
            "careful": {
                "false_alarms": {
                    "median": float(np.median(alarms)),
                    "min": int(alarms.min()),
                    "max": int(alarms.max()),
                },
                "highest_threshold": max(entry["threshold"] for entry in by_repeat),
                "by_repeat": by_repeat,
            },
            # The same threshold for all ten repeats at once: one number, for comparison.
            "careful_pooled": at(_careful_threshold(truth, probability)),
            "curve": {
                key: [point[key] for point in points]
                for key in ("threshold", "missed", "false_alarms")
            },
        }
    for name in ("network_2020", "network_best"):
        pairs = zip(
            thresholds[name]["careful"]["by_repeat"],
            thresholds["logistic"]["careful"]["by_repeat"],
            strict=True,
        )
        ratios = [mine["false_alarms"] / theirs["false_alarms"] for mine, theirs in pairs]
        thresholds[name]["careful"]["against_logistic"] = {
            "repeats_with_more_false_alarms": int(sum(ratio > 1 for ratio in ratios)),
            "lowest_ratio": float(min(ratios)),
            "highest_ratio": float(max(ratios)),
        }

    calibration: dict[str, Any] = {}
    edges = np.linspace(0, 1, 11)
    for name in scored:
        probability = predictions[name].to_numpy()
        wrong = (probability >= 0.5) != truth
        sure = (probability >= 0.99) | (probability <= 0.01)
        bins = np.clip(np.digitize(probability, edges) - 1, 0, 9)
        calibration[name] = {
            "brier": float(np.mean((probability - truth) ** 2)),
            "sure_share": float(sure.mean()),
            "wrong_per_repeat": float(wrong.sum() / repeats),
            "wrong_and_sure_per_repeat": float((wrong & sure).sum() / repeats),
            # The same count with other definitions of "sure", to see what hangs on the choice.
            "wrong_and_sure_per_repeat_at": {
                str(level): float(
                    (wrong & ((probability >= level) | (probability <= 1 - level))).sum() / repeats
                )
                for level in (0.9, 0.95, 0.999)
            },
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
    wrong_share = _wrong_share(predictions, CONTENDERS)
    failing = (wrong_share > 0.5).sum(axis=1)
    hard = failing[failing > 0].sort_values(ascending=False, kind="stable")
    for_all = failing.index[failing == len(CONTENDERS)]
    # The usual mistakes of the logistic regression, and those that some other model avoids.
    own = wrong_share["logistic"] > 0.5
    rivals = [name for name in CONTENDERS if name != "logistic"]
    avoided = own & (wrong_share[rivals].min(axis=1) < 0.5)
    benign_features = tumours.features[~tumours.malignant]
    malignant_features = tumours.features[tumours.malignant]
    # The four features that separate the classes best when used alone, and the features on
    # which a higher value goes with malignancy, to rank a tumour on all of them.
    alone = {name: float(roc_auc_score(tumours.y, tumours.features[name])) for name in FEATURES}
    strongest = sorted(FEATURES, key=lambda name: -max(alone[name], 1 - alone[name]))[:4]
    rising = [name for name in FEATURES if alone[name] > 0.5]

    def percentile(among: pd.DataFrame, sample: int, name: str) -> float:
        """The share of the tumours in ``among`` that lie below this one on a feature."""
        return float((among[name] < tumours.features[name].iloc[sample]).mean() * 100)

    def describe(sample: int, count: int) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "sample": sample,
            "id": int(tumours.ids[sample]),
            "malignant": bool(tumours.malignant[sample]),
            "models_usually_wrong": count,
            # Where it would rank among the benign tumours (50 is the benign median), and among
            # the malignant ones, on the four features that separate the classes best.
            "percentile_among_benign": {
                name: percentile(benign_features, sample, name) for name in strongest
            },
            "percentile_among_malignant": {
                name: percentile(malignant_features, sample, name) for name in strongest
            },
        }
        if count == len(CONTENDERS):
            ranks = {name: percentile(benign_features, sample, name) for name in rising}
            top = sorted(ranks, key=lambda name: -ranks[name])[:3]
            entry["wrong_in_share_of_all_predictions"] = float(
                wrong_share.loc[sample].to_numpy().mean()
            )
            # Out of all thirty features: where it looks least like a benign tumour.
            entry["highest_percentiles_among_benign"] = {name: ranks[name] for name in top}
            entry["features_above_nine_in_ten_benign"] = int(
                sum(rank > 90 for rank in ranks.values())
            )
        return entry

    payload: dict[str, Any] = {
        "repeats": repeats,
        "malignant": malignant,
        "benign": benign,
        "thresholds": thresholds,
        "calibration": calibration,
        "hard": {
            "contenders": len(CONTENDERS),
            "strongest_features": strongest,
            "features_where_higher_means_malignant": len(rising),
            "wrong_for_at_least_one": int((failing > 0).sum()),
            "malignant_among_them": int(tumours.malignant[hard.index.to_numpy()].sum()),
            "wrong_for_most": int((failing > len(CONTENDERS) / 2).sum()),
            "wrong_for_all": len(for_all),
            "malignant_among_wrong_for_all": int(tumours.malignant[for_all.to_numpy()].sum()),
            "never_wrong_for_any": int((wrong_share.max(axis=1) == 0).sum()),
            "by_number_of_models": {
                str(count): int((failing == count).sum()) for count in range(1, len(CONTENDERS) + 1)
            },
            "wrong_per_model": {name: int((wrong_share[name] > 0.5).sum()) for name in CONTENDERS},
            "wrong_for_the_regression_and_usually_right_for_another_model": int(avoided.sum()),
            # Per repeat: the mistakes each model makes, and those on the tumours wrong for all.
            "mistakes_per_repeat": {name: float(wrong_share[name].sum()) for name in CONTENDERS},
            "mistakes_per_repeat_on_those_wrong_for_all": {
                name: float(wrong_share.loc[for_all, name].sum()) for name in CONTENDERS
            },
            "tumours": [
                describe(sample, count)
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
        "worst_perimeter": ("worst perimeter",),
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
    # For how many of the ten measurements the "worst" value says more than the mean and the error.
    worst_says_most = sum(
        alone[f"worst {name}"]["auc"]
        > max(alone[f"mean {name}"]["auc"], alone[f"{name} error"]["auc"])
        for name in MEASUREMENTS
    )
    payload = {
        "alone": alone,
        "measurements_where_the_worst_value_says_most": int(worst_says_most),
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
