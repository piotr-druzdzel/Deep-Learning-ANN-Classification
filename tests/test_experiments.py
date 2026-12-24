from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cancer_ann import data, experiments, models


def test_the_split_of_2020_is_drawn_again_exactly(tumours: data.Tumours) -> None:
    train, validation, test = experiments.split_2020(tumours)

    assert (len(train), len(validation), len(test)) == (341, 114, 114)
    assert len(set(train) | set(validation) | set(test)) == 569
    # The notebook's report lists 43 and 71 test patients per class.
    assert int(tumours.y[test].sum()) == 43


def test_results_are_written_as_plain_rounded_json(tmp_path: Path) -> None:
    payload = {
        "share": np.float64(1 / 3),
        "n": np.int64(7),
        "ok": np.bool_(True),
        "list": np.array([0.1234567]),
    }

    experiments.write_result(tmp_path, "demo", payload)

    assert experiments.read_result(tmp_path, "demo") == {
        "share": 0.333333,
        "n": 7,
        "ok": True,
        "list": [0.123457],
    }


def test_the_label_check_reports_what_the_notebook_really_measured(
    tumours: data.Tumours, tmp_path: Path
) -> None:
    payload = experiments.labels(tumours, tmp_path, log=lambda _: None)

    assert payload["column_name_is_right"] is False
    assert payload["by_value"]["0"]["mean_radius"] > payload["by_value"]["1"]["mean_radius"]
    reported = payload["reported_2020"]
    assert reported["accuracy"] == pytest.approx(111 / 114)
    assert reported["accuracy_ci"][0] < 0.93 < 0.99 < reported["accuracy_ci"][1]
    # The four commits of 2020: four runs on the same test patients; the last is the one reported.
    history = payload["history_2020"]
    assert [run["right"] for run in history] == [110, 112, 111, 111]
    assert history[-1]["hidden"] == [30, 20, 10]
    assert (history[-1]["missed"], history[-1]["false_alarms"]) == (1, 2)


def test_the_careful_threshold_lets_one_cancer_in_a_hundred_through() -> None:
    malignant = np.array([True] * 200 + [False] * 300)
    scores = np.vstack(
        [
            np.concatenate([np.arange(200) / 200, np.zeros(300)]),  # the benign all score zero
            np.concatenate([np.arange(200) / 200, np.full(300, 0.5)]),  # or all one half
        ]
    )

    cut, missed, alarms = experiments._careful(scores, malignant)

    assert cut.tolist() == [2 / 200, 2 / 200]  # the third lowest score among the malignant
    assert missed.tolist() == [2, 2]
    assert alarms.tolist() == [0, 300]


@pytest.fixture(scope="module")
def quick(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Every experiment in a small version, with two training seeds for the network."""
    results = tmp_path_factory.mktemp("results")
    tumours = data.load(Path(__file__).parents[1] / data.DATA_FILE)
    quiet = lambda _: None  # noqa: E731
    experiments.replay(tumours, results, quiet, seeds=2)
    experiments.lottery(tumours, results, quiet, splits=3)
    experiments.compare(tumours, results, quiet, repeats=2, folds=3, seeds=2)
    experiments.decisions(tumours, results, quiet, redraws=50)
    experiments.features(tumours, results, quiet, repeats=1, folds=3)
    experiments.learning(tumours, results, quiet, sizes=(40, 80, 160), draws=3)
    return results


def test_the_replay_records_each_run_with_both_sets_of_weights(quick: Path) -> None:
    replay = experiments.read_result(quick, "replay")

    assert replay["split"] == {"train": 341, "validation": 114, "test": 114}
    assert len(replay["runs"]) == replay["seeds"] == 2
    for run in replay["runs"]:
        assert run["last_epoch"] >= run["best_epoch"]
        assert run["best"]["brier"] <= run["last"]["brier"] + 0.05
    curve = pd.read_csv(quick / "curves" / "replay_seed0.csv")
    assert len(curve) == replay["runs"][0]["last_epoch"]


def test_the_lottery_compares_both_models_on_the_same_splits(quick: Path) -> None:
    lottery = experiments.read_result(quick, "lottery")
    table = pd.read_csv(quick / "curves" / "lottery.csv")

    assert lottery["splits"] == len(table) == 3
    assert lottery["network_better"] + lottery["same"] + lottery["logistic_better"] == 3
    assert sum(lottery["network_wrong"]["counts"].values()) == 3
    difference = lottery["network_minus_logistic"]
    assert difference["low"] <= difference["mean"] <= difference["high"]
    assert table["network_accuracy"].between(0.8, 1).all()


def test_the_comparison_is_derived_from_its_saved_predictions(quick: Path) -> None:
    compare = experiments.read_result(quick, "compare")
    predictions = pd.read_csv(quick / "predictions" / "compare.csv")

    assert set(compare["models"]) == set(models.TITLES)
    assert len(predictions) == 2 * 569 and compare["tumours"] == 569
    assert (compare["repeats"], compare["folds"], compare["seeds"]) == (2, 3, 2)
    assert list(predictions.columns[-4:]) == [
        "network_2020_s0",
        "network_2020_s1",
        "network_best_s0",
        "network_best_s1",
    ]
    assert compare["models"]["always_benign"]["missed"]["mean"] == 212
    assert compare["models"]["logistic"]["accuracy"]["mean"] > 0.95
    assert compare["models"]["logistic"]["against_logistic"]["mean_difference"] == 0
    assert compare["models"]["logistic"]["against_logistic"]["interval"] == [0, 0]
    for name in models.TITLES:
        block = compare["models"][name]
        against = block["against_logistic"]
        low, high = against["interval"]
        assert low <= against["mean_difference"] <= high
        assert against["runs_better"] + against["runs_worse"] <= block["runs"]
        assert block["runs"] == block["seeds"] * block["repeats"]
    worst = compare["models"]["always_benign"]["against_logistic"]
    assert worst["interval"][1] < 0 and worst["usual_mistakes_of_this_model_only"] > 150
    # The network has a column for each training seed, and is summed up over all of them.
    network = compare["models"]["network_2020"]
    assert (network["seeds"], network["repeats"], network["runs"]) == (2, 2, 4)
    assert network["accuracy"]["mean"] == pytest.approx(np.mean(network["accuracy_by_seed"]))
    by_seed = network["against_logistic"]["by_seed"]
    assert len(by_seed) == 2
    assert network["against_logistic"]["mean_difference"] == pytest.approx(
        np.mean([seed["mean_difference"] for seed in by_seed]), abs=1e-6
    )
    experiments.summarise_compare(quick, log=lambda _: None)  # again, from the saved predictions
    assert json.loads((quick / "compare.json").read_text()) == compare


def test_the_careful_threshold_catches_ninety_nine_of_a_hundred(quick: Path) -> None:
    decisions = experiments.read_result(quick, "decisions")

    assert (decisions["repeats"], decisions["seeds"]) == (2, 2)
    for name, block in decisions["thresholds"].items():
        careful = block["careful"]
        assert block["runs"] == len(careful["by_run"]) == (2 if name == "logistic" else 4)
        for entry in careful["by_run"]:
            assert entry["missed"] <= 0.01 * 212
            assert entry["threshold"] <= 0.5
        alarms = careful["false_alarms"]
        assert alarms["min"] <= alarms["median"] <= alarms["max"]
        assert alarms["median"] >= block["at_half"]["false_alarms"]
        # What it costs to miss no more than 0, 1, 2, ... cancers: less and less, and the cost
        # of missing two is the careful threshold itself.
        cost = block["trade_off"]["false_alarms"]
        assert block["trade_off"]["missed"] == list(range(15))
        assert cost["median"] == sorted(cost["median"], reverse=True)
        assert cost["median"][2] == alarms["median"]
        assert all(
            low <= middle <= high
            for low, middle, high in zip(
                cost["lower_quartile"], cost["median"], cost["upper_quartile"], strict=True
            )
        )
    careful = decisions["thresholds"]["network_2020"]["careful"]
    assert [(run["seed"], run["repeat"]) for run in careful["by_run"]] == [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
    ]
    assert len(careful["median_by_seed"]) == 2
    against = careful["against_logistic"]
    assert 0 <= against["runs_with_more_false_alarms"] <= against["runs"] == 4
    assert against["lowest_ratio_by_seed"] <= against["highest_ratio_by_seed"]
    assert 0 <= against["share_of_redraws_with_a_higher_median"] <= 1
    assert against["ratio_of_medians_interval"][0] <= against["ratio_of_medians_interval"][1]
    for name, block in decisions["calibration"].items():
        runs = decisions["thresholds"][name]["runs"]
        assert block["wrong_and_sure_per_repeat"] <= block["wrong_per_repeat"]
        assert sum(part["n"] for part in block["bins"]) == 569 * runs
        assert block["wrong_and_sure_per_repeat"] == pytest.approx(
            np.mean(block["wrong_and_sure_per_repeat_by_seed"])
        )
    extra = decisions["calibration"]["network_2020"]["wrong_and_sure_more_than_the_regression"]
    assert extra["interval"][0] <= extra["mean"] <= extra["interval"][1]


def test_hard_cases_are_counted_per_tumour_across_the_models(quick: Path) -> None:
    hard = experiments.read_result(quick, "decisions")["hard"]

    assert hard["contenders"] == len(experiments.CONTENDERS) == 8
    assert hard["wrong_for_all"] <= hard["wrong_for_most"] <= hard["wrong_for_at_least_one"]
    assert len(hard["tumours"]) == hard["wrong_for_at_least_one"]
    assert hard["never_wrong_for_any"] + hard["wrong_for_at_least_one"] <= 569
    assert all(1 <= entry["models_usually_wrong"] <= 8 for entry in hard["tumours"])
    assert sum(hard["by_number_of_models"].values()) == hard["wrong_for_at_least_one"]
    assert hard["by_number_of_models"]["8"] == hard["wrong_for_all"]
    assert hard["malignant_among_them"] == sum(entry["malignant"] for entry in hard["tumours"])
    counts = [entry["models_usually_wrong"] for entry in hard["tumours"]]
    assert counts == sorted(counts, reverse=True)
    for entry in hard["tumours"]:
        assert set(entry["percentile_among_benign"]) == set(entry["percentile_among_malignant"])
        assert ("highest_percentiles_among_benign" in entry) == (entry["models_usually_wrong"] == 8)
    for name in experiments.CONTENDERS:
        on_the_shared = hard["mistakes_per_repeat_on_those_wrong_for_all"][name]
        assert 0.5 * hard["wrong_for_all"] <= on_the_shared <= hard["mistakes_per_repeat"][name]


def test_single_features_and_groups_are_scored(quick: Path) -> None:
    features = experiments.read_result(quick, "features")

    assert len(features["alone"]) == 30
    assert all(0.5 <= entry["auc"] <= 1 for entry in features["alone"].values())
    assert features["alone"]["worst perimeter"]["higher_means_malignant"] is True
    assert features["groups"]["all"]["features"] == 30
    assert features["groups"]["plane_1995"]["features"] == 3
    assert features["groups"]["worst_perimeter"]["features"] == 1
    assert 0 <= features["measurements_where_the_worst_value_says_most"] <= 10
    assert features["radius_perimeter_correlation"] > 0.99
    assert features["a_plane_separates_all_tumours"] is True  # as the documentation says


def test_the_learning_curve_compares_both_models_draw_by_draw(quick: Path) -> None:
    learning = experiments.read_result(quick, "learning")
    table = pd.read_csv(quick / "curves" / "learning.csv")

    assert learning["sizes"] == [40, 80, 160] and learning["draws"] == 3
    assert len(table) == 3 * 3 and set(table["draw"]) == {0, 1, 2}
    for size, point in learning["curve"].items():
        for name in ("logistic", "network_2020", "network_best"):
            assert point[name]["low"] <= point[name]["mean"] <= point[name]["high"]
            assert point[name]["mean"] == pytest.approx(
                table.loc[table["size"] == int(size), name].mean(), abs=1e-5
            )
        ahead = point["logistic_minus_network"]
        assert ahead["mean"] == pytest.approx(
            point["logistic"]["mean"] - point["network_2020"]["mean"], abs=1e-5
        )
    # 80 is twice 40, and 160 is all there is in this small version.
    assert "logistic_minus_network_with_twice" in learning["curve"]["40"]
    assert "logistic_minus_network_with_twice" not in learning["curve"]["160"]
    assert learning["curve"]["160"]["logistic_minus_network_with_all"] == pytest.approx(
        learning["curve"]["160"]["logistic_minus_network"]
    )


def test_training_sets_are_nested_and_keep_the_share_of_each_class(
    tumours: data.Tumours, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every size is a part of the next one, drawn from patients outside the test."""
    seen: dict[int, set[int]] = {}

    class Spy:
        """Stands in for both models and notes which patients it was given."""

        def __init__(self, *_: object) -> None:
            self.share = 0.0

        def fit(self, x: np.ndarray, y: np.ndarray) -> Spy:
            seen[len(x)] = {int(np.flatnonzero((tumours.x == row).all(axis=1))[0]) for row in x}
            self.share = float(y.mean())
            return self

        def predict_proba(self, x: np.ndarray, *, best: bool = False) -> np.ndarray:
            return np.tile([1 - self.share, self.share], (len(x), 1))

    monkeypatch.setattr(models, "logistic", Spy)
    monkeypatch.setattr(models, "network", Spy)

    rows = experiments._learning_draw(tumours, 0, (20, 80, 455), 114)

    assert [row["size"] for row in rows] == [20, 80, 455]
    assert seen[20] < seen[80] < seen[455] and len(seen[455]) == 455
    shares = [tumours.y[sorted(seen[size])].mean() for size in (20, 80, 455)]
    assert shares == pytest.approx([212 / 569] * 3, abs=0.03)
