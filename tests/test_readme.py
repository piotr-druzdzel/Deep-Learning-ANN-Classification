"""The prose of the README quotes its numbers by hand. Here they are read out of ``results/``
again, so that a new run of the experiments cannot leave an old number standing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cancer_ann.experiments import read_result

ROOT = Path(__file__).parents[1]


def result(name: str) -> dict[str, Any]:
    return read_result(ROOT / "results", name)


def percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def ordinal(value: float) -> str:
    number = round(value)
    ending = (
        "th" if 10 <= number % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    )
    return f"{number}{ending}"


def missing(quotes: list[str]) -> list[str]:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    return [quote for quote in quotes if quote not in text]


def test_the_replay_and_the_lottery_are_quoted_as_they_came_out() -> None:
    replay, lottery, reported = (
        result("replay"),
        result("lottery"),
        result("labels")["reported_2020"],
    )
    wrong, accuracy = replay["wrong"], replay["accuracy"]
    splits, counts = lottery["network_accuracy"], lottery["network_wrong"]["counts"]
    at_most_seven = sum(
        count for wrong_patients, count in counts.items() if int(wrong_patients) <= 7
    )

    assert not missing(
        [
            f"gets between {wrong['min']} and {wrong['max']} of them wrong",
            f"it scores between {splits['min']:.0%} and {splits['max']:.0%}",
            f"Between {wrong['min']} and {wrong['max']} of the 114 test patients are diagnosed wrongly: "
            f"an accuracy between {percent(accuracy['min'])} and {percent(accuracy['max'])}",
            f"Between {lottery['network_wrong']['min']} and {lottery['network_wrong']['max']} wrong: "
            f"an accuracy between {percent(splits['min'])} and {splits['max']:.0%}",
            f"In {at_most_seven} of the {lottery['splits']} splits, at most 7 are wrong ({percent(1 - 7 / 114)} or more)",
            f"runs from {percent(reported['accuracy_ci'][0])} to {percent(reported['accuracy_ci'][1])}",
            f"it runs from {reported['sensitivity_ci'][0]:.0%} to {percent(reported['sensitivity_ci'][1])}",
            f"the regression is better in {lottery['logistic_better']}, the network in "
            f"{lottery['network_better']}, and they tie in {lottery['same']}",
            f"the best epoch was the {ordinal(replay['best_epoch']['mean'])} on average, "
            f"and the weights kept were those of the {ordinal(replay['last_epoch']['mean'])}",
            f"({percent(accuracy['mean'])} against {percent(replay['accuracy_best_weights']['mean'])} with the best weights)",
        ]
    )


def test_keras_itself_agrees_with_the_replay() -> None:
    keras, replay = result("keras_check"), result("replay")
    in_pytorch = [run["last"]["missed"] + run["last"]["false_alarms"] for run in replay["runs"]]
    mean = sum(in_pytorch) / len(in_pytorch)

    assert keras["seeds"] == replay["seeds"] and keras["split"] == replay["split"]
    assert abs(keras["wrong"]["mean"] - mean) < 0.5
    assert abs(keras["wrong"]["min"] - min(in_pytorch)) <= 1
    assert abs(keras["wrong"]["max"] - max(in_pytorch)) <= 1
    assert abs(keras["best_epoch"]["mean"] - replay["best_epoch"]["mean"]) < 10
    assert not missing(
        [
            f"Keras gets between {keras['wrong']['min']} and {keras['wrong']['max']} of the 114 wrong, "
            f"{keras['wrong']['mean']:.1f} on average, with its best epoch around the {ordinal(keras['best_epoch']['mean'])}",
            f"The replay gets between {min(in_pytorch)} and {max(in_pytorch)} wrong, {mean:.1f} on average, "
            f"with its best epoch around the {ordinal(replay['best_epoch']['mean'])}",
        ]
    )


def test_the_comparison_is_quoted_as_it_came_out() -> None:
    models = result("compare")["models"]
    logistic, network, plane = models["logistic"], models["network_2020"], models["plane_1995"]
    against = network["against_logistic"]
    low, high = (-edge * 100 for edge in reversed(against["interval"]))
    top_four = sorted((block["accuracy"]["mean"] for block in models.values()), reverse=True)[:4]

    assert against["repeats_worse"] == 10  # "ahead in all ten repeats"
    assert 3 <= -against["mean_difference"] * 569 <= 4  # "three or four tumours out of 569"
    assert not missing(
        [
            f"scores {percent(logistic['accuracy']['mean'])} in cross-validation",
            f"has 1,771 and scores {percent(network['accuracy']['mean'])}",
            f"It scores {-against['mean_difference'] * 100:.1f} of a percentage point more",
            f"from {high:.1f} points behind the regression to {-low:.1f} points ahead",
            f"on {against['tumours_worse']} tumours and less often on {against['tumours_better']}",
            f"comes closest, with {percent(models['svm']['accuracy']['mean'])}",
            f"scores {percent(plane['accuracy']['mean'])} in my cross-validation",
            f"The top four are within {(top_four[0] - top_four[3]) * 100:.1f} points of each other",
        ]
    )
    assert all(
        block["against_logistic"]["interval"][1] >= 0
        for block in models.values()
        if block["accuracy"]["mean"] >= top_four[3]
    )  # "the interval ... includes zero"


def test_confidence_and_thresholds_are_quoted_as_they_came_out() -> None:
    decisions = result("decisions")
    sure, cuts = decisions["calibration"], decisions["thresholds"]
    as_trained, restored, simple = sure["network_2020"], sure["network_best"], sure["logistic"]

    def alarms(name: str) -> dict[str, float]:
        counts: dict[str, float] = cuts[name]["careful"]["false_alarms"]
        return counts

    def median(name: str) -> str:
        return f"{alarms(name)['median']:.0f} ({alarms(name)['median'] / 357:.0%})"

    ratio = cuts["network_2020"]["careful"]["against_logistic"]
    assert ratio["repeats_with_more_false_alarms"] == 10 and ratio["lowest_ratio"] >= 2
    assert (
        cuts["network_best"]["careful"]["against_logistic"]["repeats_with_more_false_alarms"] == 10
    )
    assert cuts["network_2020"]["careful"]["highest_threshold"] < 0.001
    logistic_cuts = [entry["threshold"] for entry in cuts["logistic"]["careful"]["by_repeat"]]
    assert min(logistic_cuts) >= 0.02 and max(logistic_cuts) <= 0.085
    assert not missing(
        [
            f"Of its {as_trained['wrong_per_repeat']:.1f} mistakes per round, it makes "
            f"{as_trained['wrong_and_sure_per_repeat']:.1f} with more than 99% confidence; the logistic "
            f"regression, {simple['wrong_and_sure_per_repeat']:.1f} of {simple['wrong_per_repeat']:.1f}",
            f"about {as_trained['sure_share']:.0%} of its answers. Of its {as_trained['wrong_per_repeat']:.1f} "
            f"wrong diagnoses per round, it is sure about {as_trained['wrong_and_sure_per_repeat']:.1f}",
            f"restored:** {restored['wrong_and_sure_per_repeat']:.1f} of {restored['wrong_per_repeat']:.1f}",
            f"is sure about {simple['sure_share']:.0%} of its answers, and about "
            f"{simple['wrong_and_sure_per_repeat']:.1f} of its {simple['wrong_per_repeat']:.1f} mistakes",
            f"cancers missed, of 212 | {cuts['logistic']['at_half']['missed']:.1f} | {cuts['network_2020']['at_half']['missed']:.1f} |",
            f"false alarms, of 357 | {cuts['logistic']['at_half']['false_alarms']:.1f} | {cuts['network_2020']['at_half']['false_alarms']:.1f} |",
            f"median of the ten repeats | {median('logistic')} | {median('network_2020')} |",
            f"| {alarms('logistic')['min']} and {alarms('logistic')['max']} | "
            f"{alarms('network_2020')['min']} and {alarms('network_2020')['max']} |",
            f"between {ratio['lowest_ratio']:.1f} and {ratio['highest_ratio']:.1f} times as many",
            f"{alarms('network_best')['min']} to {alarms('network_best')['max']} false alarms",
        ]
    )
    # '"Sure" is a choice': the order of the three models is the same for every definition.
    for level in as_trained["wrong_and_sure_per_repeat_at"]:
        counts = [
            block["wrong_and_sure_per_repeat_at"][level] for block in (simple, restored, as_trained)
        ]
        assert counts == sorted(counts)


def test_the_hard_cases_are_quoted_as_they_came_out() -> None:
    hard = result("decisions")["hard"]
    by_number = hard["by_number_of_models"]
    for_all = [
        entry for entry in hard["tumours"] if entry["models_usually_wrong"] == hard["contenders"]
    ]
    among_benign = sorted(
        (
            min(entry["percentile_among_benign"].values()),
            max(entry["percentile_among_benign"].values()),
        )
        for entry in for_all
    )
    among_malignant = max(max(entry["percentile_among_malignant"].values()) for entry in for_all)

    strongest = [name.removeprefix("worst ") for name in hard["strongest_features"]]
    stands_out = [
        list(entry["highest_percentiles_among_benign"])
        for entry in for_all
        if min(entry["highest_percentiles_among_benign"].values()) > 98
    ]

    assert all(name.startswith("worst ") for name in hard["strongest_features"])
    assert hard["wrong_for_all"] == hard["malignant_among_wrong_for_all"] == 4  # "four cancers"
    assert stands_out == [["radius error", "area error", "perimeter error"]]
    assert result("features")["a_plane_separates_all_tumours"] is True
    assert all(entry["wrong_in_share_of_all_predictions"] == 1 for entry in for_all)  # "every time"
    assert by_number["6"] == by_number["7"] == 0
    assert among_malignant < 100 / 6  # "in the lowest sixth of the malignant tumours"
    assert set(hard["mistakes_per_repeat_on_those_wrong_for_all"].values()) == {4.0}
    assert not missing(
        [
            f"{hard['never_wrong_for_any']} of the 569 tumours are never misdiagnosed",
            f"**{hard['never_wrong_for_any']} of the 569 tumours** are never diagnosed wrongly",
            f"**{hard['wrong_for_at_least_one']}** are wrong in most repeats for at least one model; "
            f"{hard['malignant_among_them']} of them are malignant",
            f"{by_number['1']} are wrong for one model, {by_number['2']} for two, {by_number['3']} for three "
            f"and {by_number['4'] + by_number['5']} for four or five",
            f"(the worst {', '.join(strongest[:-1])} and {strongest[-1]})",
            f"between the {ordinal(among_benign[0][0])} and the {ordinal(among_benign[0][1])} percentile",
            f"lie between the {ordinal(among_benign[1][0])} and the "
            f"{ordinal(max(high for _, high in among_benign))}",
            f"of the {hard['wrong_per_model']['logistic']} tumours that the logistic regression usually gets wrong, "
            f"{hard['wrong_for_the_regression_and_usually_right_for_another_model']} are usually right",
            f"4 mistakes per round, {4 / 569 * 100:.1f} of a percentage point",
        ]
    )


def test_features_and_the_learning_curve_are_quoted_as_they_came_out() -> None:
    features, learning = result("features"), result("learning")
    groups, alone = features["groups"], features["alone"]
    curve = {size: learning["curve"][str(size)] for size in learning["sizes"]}

    def at(size: int, model: str) -> str:
        return percent(curve[size][model]["mean"])

    assert features["measurements_where_the_worst_value_says_most"] == 8  # "eight of the ten"
    assert curve[160]["logistic"]["mean"] > curve[455]["network_best"]["mean"]
    assert not missing(
        [
            f"score {percent(groups['worst']['accuracy']['mean'])} by themselves. "
            f"All thirty score {percent(groups['all']['accuracy']['mean'])}",
            f"scores {percent(groups['worst']['accuracy']['mean'])}, against "
            f"{percent(groups['all']['accuracy']['mean'])} for all thirty",
            f"The ten means score {percent(groups['mean']['accuracy']['mean'])}, and the ten standard errors "
            f"{percent(groups['error']['accuracy']['mean'])}",
            f"has an AUC of {alone['worst perimeter']['auc']:.3f}. A classifier built on it alone scores "
            f"{percent(groups['worst_perimeter']['accuracy']['mean'])} and misses "
            f"{groups['worst_perimeter']['missed']['mean']:.0f} of the 212 cancers",
            f"correlate at {features['radius_perimeter_correlation']:.3f}. Of the {features['pairs']} pairs of "
            f"features, {features['pairs_correlated_above_0.9']} correlate above 0.9",
            f"scores {at(20, 'logistic')} with 20 patients and {at(160, 'logistic')} with 160",
            f"scores {at(20, 'network_best')} with 20 patients, {at(160, 'network_best')} with 160 and "
            f"{at(455, 'network_best')} with 455",
            f"({at(160, 'logistic')}, {at(320, 'logistic')} and {at(455, 'logistic')} with 160, 320 and 455)",
        ]
    )
