"""The experiments. Each writes its numbers to ``results/`` as JSON, so that every figure and
every number of the README can be traced. Folds, splits and draws are spread over the
processor cores; all seven experiments together take about a minute on a laptop.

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
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from cancer_ann import evaluate, models, network
from cancer_ann.data import FEATURES, LEGACY_CSV, MEASUREMENTS, Tumours, check_legacy_labels

Log = Callable[[str], None]
EXPERIMENTS = ("labels", "replay", "lottery", "compare", "decisions", "features", "learning")
# The models whose mistakes are compared tumour by tumour: all but the two baselines.
CONTENDERS = tuple(name for name in models.TITLES if name not in {"always_benign", "one_question"})
# The models whose scores are looked at, not only their verdicts.
SCORED = ("logistic", *models.NETWORKS)
# In the comparison the network is trained with this many seeds on every fold. A seed sets the
# starting weights, the order of the batches, the dropout and which rows decide when to stop.
SEEDS = 5
# What the 2020 notebook printed for its test set of 114 patients, with the classes named as
# the original file names them: 43 malignant (42 found, 1 missed), 71 benign (69 cleared).
REPORTED_2020 = {"n": 114, "malignant": 43, "benign": 71, "missed": 1, "false_alarms": 2}
# The four commits of 23 June 2020 are four runs on those same 114 patients. Read off the report
# that each committed notebook printed, in the same way. The last one is the run above.
HISTORY_2020: tuple[dict[str, Any], ...] = (
    {"commit": "447b77c", "hidden": [30, 30], "missed": 2, "false_alarms": 2},
    {"commit": "f9ec49a", "hidden": [30, 30, 30], "missed": 1, "false_alarms": 1},
    {"commit": "e0574bf", "hidden": [30, 30, 30], "missed": 2, "false_alarms": 1},
    {"commit": "385d1aa", "hidden": [30, 20, 10], "missed": 1, "false_alarms": 2},
)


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


def _spread(values: Iterable[float]) -> dict[str, float]:
    array = np.asarray(list(values), dtype=float)
    return {
        "mean": float(array.mean()),
        "sd": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "min": float(array.min()),
        "max": float(array.max()),
    }


def _mean_interval(values: Iterable[float]) -> dict[str, float]:
    """The mean of some draws, and the 95% interval of that mean (normal approximation)."""
    array = np.asarray(list(values), dtype=float)
    mean = float(array.mean())
    error = float(array.std(ddof=1) / np.sqrt(len(array))) if len(array) > 1 else 0.0
    return {"mean": mean, "low": mean - 1.96 * error, "high": mean + 1.96 * error}


def _wrong(predictions: pd.DataFrame, column: str) -> pd.Series:
    """For every tumour: the share of the repeats in which one column of predictions is wrong."""
    wrong = (predictions[column] >= 0.5) != (predictions["truth"] == 1)
    return wrong.groupby(predictions["sample"]).mean()


def _wrong_share(predictions: pd.DataFrame, names: Iterable[str]) -> pd.DataFrame:
    """For every tumour (rows) and model (columns): the share of its predictions that are wrong.

    A model without seeds predicts a tumour once per repeat; the network, once per repeat and
    training seed.
    """
    return pd.DataFrame(
        {
            name: pd.concat(
                [_wrong(predictions, column) for column in evaluate.columns(predictions, name)],
                axis=1,
            ).mean(axis=1)
            for name in names
        }
    )


def _accuracy_by_repeat(predictions: pd.DataFrame, column: str) -> np.ndarray:
    right = (predictions[column] >= 0.5) == (predictions["truth"] == 1)
    accuracy: np.ndarray = right.groupby(predictions["repeat"]).mean().to_numpy()
    return accuracy


def _runs(predictions: pd.DataFrame, model: str) -> np.ndarray:
    """A model's scores as a matrix: one row per run, one column per tumour.

    A run is one repeat with one training seed. The rows are ordered by seed, then by repeat.
    """
    return np.vstack(
        [
            predictions.pivot_table(index="repeat", columns="sample", values=column).to_numpy()
            for column in evaluate.columns(predictions, model)
        ]
    )


def _careful(
    scores: np.ndarray, malignant: np.ndarray, miss: float = 0.01
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every run: the highest threshold that still catches 99 of 100 malignant tumours,
    the malignant tumours it misses and the benign ones it flags."""
    ill, well = scores[:, malignant], scores[:, ~malignant]
    allowed = int(np.floor(miss * ill.shape[1]))
    cut = np.partition(ill, allowed, axis=1)[:, allowed]
    return cut, (ill < cut[:, None]).sum(axis=1), (well >= cut[:, None]).sum(axis=1)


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
    payload["history_2020"] = [
        run
        | {
            "wrong": run["missed"] + run["false_alarms"],
            "right": REPORTED_2020["n"] - run["missed"] - run["false_alarms"],
        }
        for run in HISTORY_2020
    ]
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
        "accuracy": _spread(run["last"]["accuracy"] for run in runs),
        "accuracy_best_weights": _spread(run["best"]["accuracy"] for run in runs),
        "wrong": {
            "min": min(wrong),
            "max": max(wrong),
            "mean": float(np.mean(wrong)),
            "counts": pd.Series(wrong).value_counts().sort_index().to_dict(),
        },
        "missed": _spread(run["last"]["missed"] for run in runs),
        "false_alarms": _spread(run["last"]["false_alarms"] for run in runs),
        "best_epoch": _spread(run["best_epoch"] for run in runs),
        "last_epoch": _spread(run["last_epoch"] for run in runs),
        "brier_last_weights": _spread(run["last"]["brier"] for run in runs),
        "brier_best_weights": _spread(run["best"]["brier"] for run in runs),
        "runs": runs,
    }
    write_result(results, "replay", payload)
    log(
        f"replay: accuracy {payload['accuracy']['min']:.3f} to {payload['accuracy']['max']:.3f} "
        f"over {seeds} training seeds (mean {payload['accuracy']['mean']:.3f})"
    )
    return payload


# 3 ─────────────────────────────────────────────────────────────────────────────────────────


def _lottery_split(tumours: Tumours, seed: int) -> dict[str, Any]:
    """One split drawn as in 2020: the network on it, and a logistic regression beside it."""
    x, y = tumours.x, tumours.y
    parts = split_2020(tumours, seed)
    train, validation, test = parts
    training, x_test, _ = _train_2020(tumours, parts, seed)
    net = evaluate.scores(y[test], network.predict(training.model, x_test))
    rest = np.concatenate([train, validation])
    fitted = models.logistic().fit(x[rest], y[rest])
    simple = evaluate.scores(y[test], fitted.predict_proba(x[test])[:, 1])
    return {
        "split": seed,
        "malignant_in_test": int(y[test].sum()),
        "network_accuracy": net["accuracy"],
        "network_missed": net["missed"],
        "network_false_alarms": net["false_alarms"],
        "logistic_accuracy": simple["accuracy"],
        "logistic_missed": simple["missed"],
        "logistic_false_alarms": simple["false_alarms"],
    }


def lottery(
    tumours: Tumours, results: Path, log: Log = print, *, splits: int = 200
) -> dict[str, Any]:
    """The same recipe on many splits of the same patients, next to a logistic regression.

    Each split gets its own training seed, so both sources of chance vary together. The
    regression is fitted on everything outside the test part; the network, as in 2020, uses a
    quarter of that to decide when to stop.
    """
    table = pd.DataFrame(evaluate.each(_lottery_split, [(tumours, seed) for seed in range(splits)]))
    folder = results / "curves"
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / "lottery.csv", index=False, float_format="%.6f")
    difference = table["network_accuracy"] - table["logistic_accuracy"]
    wrong = table["network_missed"] + table["network_false_alarms"]
    quantiles = table["network_accuracy"].quantile([0.025, 0.5, 0.975])
    payload: dict[str, Any] = {
        "splits": splits,
        "test_size": len(split_2020(tumours)[2]),
        "network_accuracy": _spread(table["network_accuracy"])
        | {
            "q025": float(quantiles.loc[0.025]),
            "median": float(quantiles.loc[0.5]),
            "q975": float(quantiles.loc[0.975]),
        },
        "logistic_accuracy": _spread(table["logistic_accuracy"]),
        "network_wrong": {
            "min": int(wrong.min()),
            "max": int(wrong.max()),
            "counts": wrong.value_counts().sort_index().to_dict(),
        },
        "network_missed": _spread(table["network_missed"]),
        "logistic_missed": _spread(table["logistic_missed"]),
        # The splits share the same 569 patients, so this interval says how well 200 splits
        # pin down their own mean, not what another set of patients would give.
        "network_minus_logistic": _mean_interval(difference),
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


def _compare_fold(
    x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, *, seeds: int
) -> dict[str, np.ndarray]:
    """Every model of the comparison on one fold; the network once for each training seed."""
    predicted = evaluate.fit_each(models.zoo())(x_train, y_train, x_test)
    for seed in range(seeds):
        fitted = models.network(seed).fit(x_train, y_train)
        predicted[f"network_2020_s{seed}"] = fitted.predict_proba(x_test)[:, 1]
        predicted[f"network_best_s{seed}"] = fitted.predict_proba(x_test, best=True)[:, 1]
    return predicted


def compare(
    tumours: Tumours,
    results: Path,
    log: Log = print,
    *,
    repeats: int = 10,
    folds: int = 10,
    seeds: int = SEEDS,
) -> dict[str, Any]:
    """Ten models on the same folds: ``repeats`` times ``folds``-fold cross-validation.

    The network is trained ``seeds`` times on every fold, because its result depends on the
    seed. Each training gives two columns: the weights kept in 2020 and those of the best epoch.
    """
    predictions = evaluate.out_of_fold(
        partial(_compare_fold, seeds=seeds),
        tumours.x,
        tumours.y,
        repeats=repeats,
        folds=folds,
        seed=0,
    )
    order = [
        *("repeat", "fold", "sample", "truth"),
        *models.zoo(),
        *(f"{name}_s{seed}" for name in models.NETWORKS for seed in range(seeds)),
    ]
    folder = results / "predictions"
    folder.mkdir(parents=True, exist_ok=True)
    # Eight significant digits: the network gives scores as small as one in a billion, and
    # where a threshold falls among them is one of the questions.
    predictions[order].to_csv(folder / "compare.csv", index=False, float_format="%.8g")
    return summarise_compare(results, log)


def summarise_compare(results: Path, log: Log = print, *, draws: int = 10_000) -> dict[str, Any]:
    """The summary of the comparison, computed from its saved predictions.

    Every model is set against the logistic regression run by run, and with an interval for
    the difference in accuracy. The interval comes from drawing the 569 tumours again with
    replacement, ``draws`` times. The tumours are drawn, not the repeats, because the repeats
    are so many looks at the same 569 tumours. The models are not trained again on each draw,
    so the interval leaves out what another sample would do to the training.
    """
    predictions = pd.read_csv(results / "predictions" / "compare.csv")
    summary = {name: evaluate.summarise(predictions, name) for name in models.TITLES}
    reference = _wrong(predictions, "logistic")
    reference_by_repeat = _accuracy_by_repeat(predictions, "logistic")
    drawn = np.random.default_rng(0).integers(0, len(reference), size=(draws, len(reference)))

    def against(wrong: pd.Series, by_run: np.ndarray) -> dict[str, Any]:
        # Per tumour: how much more often the logistic regression gets it wrong than this model.
        gain = (reference - wrong).to_numpy()
        return {
            "mean_difference": float(gain.mean()),
            "interval": [
                float(edge) for edge in np.quantile(gain[drawn].mean(axis=1), [0.025, 0.975])
            ],
            "runs_better": int((by_run > 0).sum()),
            "runs_worse": int((by_run < 0).sum()),
        }

    for name in models.TITLES:
        names = evaluate.columns(predictions, name)
        seeds = {column: _wrong(predictions, column) for column in names}
        ahead = {
            column: _accuracy_by_repeat(predictions, column) - reference_by_repeat
            for column in names
        }
        wrong = pd.concat(list(seeds.values()), axis=1).mean(axis=1)
        block = against(wrong, np.concatenate(list(ahead.values())))
        # A tumour is a model's usual mistake if most of its predictions for it are wrong.
        block["usual_mistakes_of_this_model_only"] = int(((wrong > 0.5) & (reference <= 0.5)).sum())
        block["usual_mistakes_of_the_regression_only"] = int(
            ((reference > 0.5) & (wrong <= 0.5)).sum()
        )
        if len(names) > 1:
            block["by_seed"] = [against(seeds[column], ahead[column]) for column in names]
            summary[name]["accuracy_by_seed"] = [
                float(_accuracy_by_repeat(predictions, column).mean()) for column in names
            ]
        summary[name]["against_logistic"] = block
    payload = {
        "repeats": int(predictions["repeat"].nunique()),
        "folds": int(predictions["fold"].nunique()),
        "tumours": int(predictions["sample"].nunique()),
        "seeds": len(evaluate.columns(predictions, "network_2020")),
        "redraws": draws,
        "models": summary,
    }
    write_result(results, "compare", payload)
    for name in models.TITLES:
        log(f"compare: {name:14s} accuracy {summary[name]['accuracy']['mean']:.4f}")
    return payload


# 5 ─────────────────────────────────────────────────────────────────────────────────────────


def _thresholds(
    matrices: dict[str, np.ndarray], malignant: np.ndarray, repeats: int, redraws: int
) -> dict[str, Any]:
    """Missed cancers and false alarms at the threshold of 50%, and at the threshold that
    catches 99 cancers in 100.

    That second threshold is set by the two or three cancers that a model scores lowest. It is
    found in every run separately, so that the spread shows.
    """
    seeds = len(matrices["network_2020"]) // repeats
    thresholds: dict[str, Any] = {}
    alarms_of: dict[str, np.ndarray] = {}
    for name, scores in matrices.items():
        cut, missed, alarms = _careful(scores, malignant)
        alarms_of[name] = alarms

        def at(threshold: float, scores: np.ndarray = scores) -> dict[str, float]:
            """Malignant tumours missed and benign ones flagged at a threshold, per run."""
            return {
                "threshold": float(threshold),
                "missed": float((scores[:, malignant] < threshold).sum() / len(scores)),
                "false_alarms": float((scores[:, ~malignant] >= threshold).sum() / len(scores)),
            }

        # For every number of cancers that may be missed, up to 14 of the 212: the false alarms
        # that the highest such threshold costs, in every run. Two missed is the row above.
        lowest = np.sort(scores[:, malignant], axis=1)[:, :15]
        cost = np.array(
            [(scores[:, ~malignant] >= lowest[:, [allowed]]).sum(axis=1) for allowed in range(15)]
        )
        thresholds[name] = {
            "runs": len(scores),
            "at_half": at(0.5),
            "careful": {
                "false_alarms": {
                    "median": float(np.median(alarms)),
                    "min": int(alarms.min()),
                    "max": int(alarms.max()),
                },
                "lowest_threshold": float(cut.min()),
                "highest_threshold": float(cut.max()),
                "by_run": [
                    {
                        "seed": run // repeats,
                        "repeat": run % repeats,
                        "threshold": float(cut[run]),
                        "missed": int(missed[run]),
                        "false_alarms": int(alarms[run]),
                    }
                    for run in range(len(scores))
                ],
            },
            "trade_off": {
                "missed": list(range(15)),
                "false_alarms": {
                    "median": np.median(cost, axis=1).tolist(),
                    "lower_quartile": np.quantile(cost, 0.25, axis=1).tolist(),
                    "upper_quartile": np.quantile(cost, 0.75, axis=1).tolist(),
                },
            },
        }

    # The same medians after drawing the tumours again, the malignant and the benign each among
    # themselves. A rough tool for a number that hangs on the third-lowest score, but it says
    # whether the order of the two models survives another sample.
    rng = np.random.default_rng(0)
    ill, well = np.flatnonzero(malignant), np.flatnonzero(~malignant)
    again = np.arange(len(malignant)) < len(ill)
    redrawn: dict[str, list[float]] = {name: [] for name in matrices}
    for _ in range(redraws):
        chosen = np.concatenate([rng.choice(ill, len(ill)), rng.choice(well, len(well))])
        for name, scores in matrices.items():
            redrawn[name].append(float(np.median(_careful(scores[:, chosen], again)[2])))
    simple = np.median(alarms_of["logistic"])
    for name in models.NETWORKS:
        by_seed = np.median(alarms_of[name].reshape(seeds, repeats), axis=1)
        more = alarms_of[name].reshape(seeds, repeats) > alarms_of["logistic"][None, :]
        ratio = np.array(redrawn[name]) / np.maximum(np.array(redrawn["logistic"]), 1.0)
        thresholds[name]["careful"]["median_by_seed"] = by_seed.tolist()
        thresholds[name]["careful"]["against_logistic"] = {
            "ratio_of_medians": float(np.median(alarms_of[name]) / simple),
            "lowest_ratio_by_seed": float(by_seed.min() / simple),
            "highest_ratio_by_seed": float(by_seed.max() / simple),
            "runs_with_more_false_alarms": int(more.sum()),
            "runs": int(more.size),
            "redraws": redraws,
            "share_of_redraws_with_a_higher_median": float(
                np.mean(np.array(redrawn[name]) > np.array(redrawn["logistic"]))
            ),
            "ratio_of_medians_interval": [
                float(edge) for edge in np.quantile(ratio, [0.025, 0.975])
            ],
        }
    return thresholds


def _calibration(
    matrices: dict[str, np.ndarray], malignant: np.ndarray, repeats: int, draws: int = 10_000
) -> dict[str, Any]:
    """How sure each model is, and how often it is sure and wrong.

    "Sure" is a probability of at least 99% or at most 1%. A round is one run: every tumour
    predicted once.
    """
    calibration: dict[str, Any] = {}
    edges = np.linspace(0, 1, 11)
    drawn = np.random.default_rng(0).integers(0, len(malignant), size=(draws, len(malignant)))
    confident: dict[str, np.ndarray] = {}  # per tumour: how often a model is sure and wrong
    for name, scores in matrices.items():
        truth = np.broadcast_to(malignant, scores.shape)
        wrong = (scores >= 0.5) != truth
        sure = (scores >= 0.99) | (scores <= 0.01)
        bins = np.clip(np.digitize(scores, edges) - 1, 0, 9)
        by_seed = (wrong & sure).reshape(len(scores) // repeats, repeats, -1).sum(axis=(1, 2))
        confident[name] = (wrong & sure).mean(axis=0)
        calibration[name] = {
            "brier": float(np.mean((scores - truth) ** 2)),
            "sure_share": float(sure.mean()),
            "wrong_per_repeat": float(wrong.sum() / len(scores)),
            "wrong_and_sure_per_repeat": float((wrong & sure).sum() / len(scores)),
            "wrong_and_sure_per_repeat_by_seed": (by_seed / repeats).tolist(),
            # The same count with other definitions of "sure", to see what hangs on the choice.
            "wrong_and_sure_per_repeat_at": {
                str(level): float(
                    (wrong & ((scores >= level) | (scores <= 1 - level))).sum() / len(scores)
                )
                for level in (0.9, 0.95, 0.999)
            },
            "bins": [
                {
                    "from": float(edges[index]),
                    "to": float(edges[index + 1]),
                    "n": int((bins == index).sum()),
                    "predicted": float(scores[bins == index].mean())
                    if (bins == index).any()
                    else None,
                    "observed": float(truth[bins == index].mean())
                    if (bins == index).any()
                    else None,
                }
                for index in range(10)
            ],
        }
    for name in models.NETWORKS:
        # Confident mistakes per round, more than the regression makes; the interval comes from
        # drawing the tumours again, as in the comparison.
        extra = confident[name] - confident["logistic"]
        calibration[name]["wrong_and_sure_more_than_the_regression"] = {
            "mean": float(extra.sum()),
            "interval": [
                float(edge) for edge in np.quantile(extra[drawn].sum(axis=1), [0.025, 0.975])
            ],
        }
    return calibration


def _hard_cases(tumours: Tumours, predictions: pd.DataFrame) -> dict[str, Any]:
    """The tumours that the models get wrong, and how many models each of them troubles.

    A tumour is a model's usual mistake if more than half of that model's predictions for it
    are wrong.
    """
    malignant = tumours.malignant
    wrong_share = _wrong_share(predictions, CONTENDERS)
    failing = (wrong_share > 0.5).sum(axis=1)
    hard = failing[failing > 0].sort_values(ascending=False, kind="stable")
    for_all = failing.index[failing == len(CONTENDERS)]
    # The usual mistakes of the logistic regression, and those that some other model avoids.
    own = wrong_share["logistic"] > 0.5
    rivals = [name for name in CONTENDERS if name != "logistic"]
    avoided = own & (wrong_share[rivals].min(axis=1) < 0.5)
    benign_features = tumours.features[~malignant]
    malignant_features = tumours.features[malignant]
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
            "malignant": bool(malignant[sample]),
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

    return {
        "contenders": len(CONTENDERS),
        "strongest_features": strongest,
        "features_where_higher_means_malignant": len(rising),
        "wrong_for_at_least_one": int((failing > 0).sum()),
        "malignant_among_them": int(malignant[hard.index.to_numpy()].sum()),
        "wrong_for_most": int((failing > len(CONTENDERS) / 2).sum()),
        "wrong_for_all": len(for_all),
        "malignant_among_wrong_for_all": int(malignant[for_all.to_numpy()].sum()),
        "never_wrong_for_any": int((wrong_share.max(axis=1) == 0).sum()),
        "by_number_of_models": {
            str(count): int((failing == count).sum()) for count in range(1, len(CONTENDERS) + 1)
        },
        "wrong_per_model": {name: int((wrong_share[name] > 0.5).sum()) for name in CONTENDERS},
        "wrong_for_the_regression_and_usually_right_for_another_model": int(avoided.sum()),
        # Per round: the mistakes each model makes, and those on the tumours wrong for all.
        "mistakes_per_repeat": {name: float(wrong_share[name].sum()) for name in CONTENDERS},
        "mistakes_per_repeat_on_those_wrong_for_all": {
            name: float(wrong_share.loc[for_all, name].sum()) for name in CONTENDERS
        },
        "tumours": [
            describe(sample, count)
            for sample, count in zip(hard.index.astype(int).tolist(), hard.tolist(), strict=True)
        ],
    }


def decisions(
    tumours: Tumours, results: Path, log: Log = print, *, redraws: int = 20_000
) -> dict[str, Any]:
    """Thresholds, calibration and hard cases, all from the predictions of ``compare``."""
    predictions = pd.read_csv(results / "predictions" / "compare.csv")
    repeats = int(predictions["repeat"].nunique())
    matrices = {name: _runs(predictions, name) for name in SCORED}
    payload: dict[str, Any] = {
        "repeats": repeats,
        "seeds": len(matrices["network_2020"]) // repeats,
        "malignant": int(tumours.malignant.sum()),
        "benign": int((~tumours.malignant).sum()),
        "thresholds": _thresholds(matrices, tumours.malignant, repeats, redraws),
        "calibration": _calibration(matrices, tumours.malignant, repeats),
        "hard": _hard_cases(tumours, predictions),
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
    predictions = evaluate.out_of_fold(
        evaluate.fit_each(contenders), x, y, repeats=repeats, folds=folds, seed=0
    )
    # For how many of the ten measurements the "worst" value says more than the mean and the error.
    worst_says_most = sum(
        alone[f"worst {name}"]["auc"]
        > max(alone[f"mean {name}"]["auc"], alone[f"{name} error"]["auc"])
        for name in MEASUREMENTS
    )
    payload = {
        "alone": alone,
        "measurements_where_the_worst_value_says_most": int(worst_says_most),
        "features_where_lower_means_malignant": sorted(
            name for name, entry in alone.items() if not entry["higher_means_malignant"]
        ),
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


def _learning_draw(
    tumours: Tumours, draw: int, sizes: tuple[int, ...], held_out: int
) -> list[dict[str, float]]:
    """One draw: patients held out for the test, and nested training sets from the others.

    Every training set is a part of the next larger one, with both classes in the proportion
    of the whole. Both models learn from the same patients and are tested on the same others,
    so the sizes and the models can be compared draw by draw.
    """
    x, y = tumours.x, tumours.y
    pool, test = train_test_split(
        np.arange(len(y)), test_size=held_out, stratify=y, random_state=draw
    )
    rng = np.random.default_rng(draw)
    ill, well = rng.permutation(pool[y[pool] == 1]), rng.permutation(pool[y[pool] == 0])
    rows = []
    for size in sizes:
        taken = round(size * len(ill) / len(pool))
        train = np.concatenate([ill[:taken], well[: size - taken]])
        simple = models.logistic().fit(x[train], y[train])
        net = models.network(draw).fit(x[train], y[train])
        rows.append(
            {
                "draw": draw,
                "size": size,
                "logistic": evaluate.scores(y[test], simple.predict_proba(x[test])[:, 1])[
                    "accuracy"
                ],
                "network_2020": evaluate.scores(y[test], net.predict_proba(x[test])[:, 1])[
                    "accuracy"
                ],
                "network_best": evaluate.scores(
                    y[test], net.predict_proba(x[test], best=True)[:, 1]
                )["accuracy"],
            }
        )
    return rows


def learning(
    tumours: Tumours,
    results: Path,
    log: Log = print,
    *,
    sizes: tuple[int, ...] = (20, 40, 80, 160, 320, 455),
    draws: int = 200,
    held_out: int = 114,
) -> dict[str, Any]:
    """Accuracy on 114 held-out patients after training on 20, 40, ... 455 of the others.

    The intervals say how well the draws pin down their own mean. The draws share the same 569
    patients, so they do not say what another set of patients would give.
    """
    rows = evaluate.each(
        _learning_draw, [(tumours, draw, sizes, held_out) for draw in range(draws)]
    )
    table = pd.DataFrame([row for draw in rows for row in draw])
    folder = results / "curves"
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / "learning.csv", index=False, float_format="%.6f")
    wide = {
        name: table.pivot_table(index="draw", columns="size", values=name)
        for name in ("logistic", "network_2020", "network_best")
    }
    simple, net = wide["logistic"], wide["network_2020"]
    curve: dict[str, Any] = {}
    for size in sizes:
        curve[str(size)] = {name: _mean_interval(wide[name][size]) for name in wide} | {
            # The regression against the network on the same patients, draw by draw ...
            "logistic_minus_network": _mean_interval(simple[size] - net[size]),
            # ... against the network that was given every patient there is ...
            "logistic_minus_network_with_all": _mean_interval(simple[size] - net[max(sizes)]),
        }
        if 2 * size in sizes:  # ... and against the network with twice as many.
            curve[str(size)]["logistic_minus_network_with_twice"] = _mean_interval(
                simple[size] - net[2 * size]
            )
        log(f"learning: {size} patients, logistic {curve[str(size)]['logistic']['mean']:.3f}")
    payload = {"draws": draws, "test_size": held_out, "sizes": list(sizes), "curve": curve}
    write_result(results, "learning", payload)
    return payload
