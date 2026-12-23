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


def test_the_careful_threshold_lets_one_cancer_in_a_hundred_through() -> None:
    truth = np.array([True] * 200 + [False] * 300)
    score = np.concatenate([np.arange(200) / 200, np.zeros(300)])

    cut = experiments._careful_threshold(truth, score)

    assert cut == 2 / 200  # the third lowest score among the malignant
    assert int((truth & (score < cut)).sum()) == 2


@pytest.fixture(scope="module")
def quick(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Every experiment in a small version: a few seconds instead of a few minutes."""
    results = tmp_path_factory.mktemp("results")
    tumours = data.load(Path(__file__).parents[1] / data.DATA_FILE)
    quiet = lambda _: None  # noqa: E731
    experiments.replay(tumours, results, quiet, seeds=2)
    experiments.lottery(tumours, results, quiet, splits=3)
    experiments.compare(tumours, results, quiet, repeats=1, folds=3)
    experiments.decisions(tumours, results, quiet)
    experiments.features(tumours, results, quiet, repeats=1, folds=3)
    experiments.learning(tumours, results, quiet, sizes=(40, 160), draws=2)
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
    assert table["network_accuracy"].between(0.8, 1).all()


def test_the_comparison_is_derived_from_its_saved_predictions(quick: Path) -> None:
    compare = experiments.read_result(quick, "compare")
    predictions = pd.read_csv(quick / "predictions" / "compare.csv")

    assert set(compare["models"]) == set(models.TITLES)
    assert len(predictions) == 569 and compare["tumours"] == 569
    assert compare["models"]["always_benign"]["missed"]["mean"] == 212
    assert compare["models"]["logistic"]["accuracy"]["mean"] > 0.95
    assert compare["models"]["logistic"]["against_logistic"]["mean_difference"] == 0
    assert compare["models"]["logistic"]["against_logistic"]["interval"] == [0, 0]
    for name in models.TITLES:
        against = compare["models"][name]["against_logistic"]
        low, high = against["interval"]
        assert low <= against["mean_difference"] <= high
        assert against["tumours_better"] + against["tumours_worse"] <= 569
    worst = compare["models"]["always_benign"]["against_logistic"]
    assert worst["interval"][1] < 0 and worst["tumours_worse"] > 150
    experiments.summarise_compare(quick, log=lambda _: None)  # again, from the saved predictions
    assert json.loads((quick / "compare.json").read_text()) == compare


def test_the_careful_threshold_catches_ninety_nine_of_a_hundred(quick: Path) -> None:
    decisions = experiments.read_result(quick, "decisions")

    for block in decisions["thresholds"].values():
        careful = block["careful"]
        assert len(careful["by_repeat"]) == decisions["repeats"] == 1
        for entry in careful["by_repeat"]:
            assert entry["missed"] <= 0.01 * 212
            assert entry["threshold"] <= 0.5
            assert entry["false_alarms"] >= block["at_half"]["false_alarms"]
        alarms = careful["false_alarms"]
        assert alarms["min"] <= alarms["median"] <= alarms["max"]
        assert block["careful_pooled"]["missed"] <= 0.01 * 212 + 1e-9
        assert len(block["curve"]["threshold"]) == len(block["curve"]["missed"])
    against = decisions["thresholds"]["network_2020"]["careful"]["against_logistic"]
    assert 0 <= against["repeats_with_more_false_alarms"] <= 1
    assert against["lowest_ratio"] <= against["highest_ratio"]
    for block in decisions["calibration"].values():
        assert block["wrong_and_sure_per_repeat"] <= block["wrong_per_repeat"]
        assert sum(part["n"] for part in block["bins"]) == 569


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


def test_the_learning_curve_has_one_point_per_size(quick: Path) -> None:
    learning = experiments.read_result(quick, "learning")

    assert learning["sizes"] == [40, 160]
    assert set(learning["curve"]["40"]) == {"logistic", "network_best"}
