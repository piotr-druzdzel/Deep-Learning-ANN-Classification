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


def whole(value: float) -> str:
    """A median of an even number of counts can end in one half: that half is rounded up."""
    return str(int(value + 0.5))


def missing(quotes: list[str]) -> list[str]:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    return [quote for quote in quotes if quote not in text]


def test_the_replay_the_lottery_and_the_history_are_quoted_as_they_came_out() -> None:
    replay, lottery, labels = result("replay"), result("lottery"), result("labels")
    reported, history = labels["reported_2020"], labels["history_2020"]
    wrong, accuracy = replay["wrong"], replay["accuracy"]
    splits, counts = lottery["network_accuracy"], lottery["network_wrong"]["counts"]
    at_most_seven = sum(count for patients, count in counts.items() if int(patients) <= 7)
    right = [run["right"] for run in history]

    assert history[1]["hidden"] == history[2]["hidden"]  # "the same architecture, trained twice"
    assert len({tuple(run["hidden"]) for run in history}) == 3  # "with three architectures"
    assert max(right) != right[-1]  # "not the one with the best test score"
    assert not missing(
        [
            f"gets between {wrong['min']} and {wrong['max']} of them wrong",
            f"it scores between {splits['min']:.0%} and {splits['max']:.0%}",
            f"got {right[1]} patients right and then {right[2]}",
            f"{right[0]}, {right[1]}, {right[2]} and {right[3]} right. The second and the third",
            f"{right[1]} right, then {right[2]}",
            f"Between {wrong['min']} and {wrong['max']} of the 114 test patients are diagnosed wrongly: "
            f"an accuracy between {percent(accuracy['min'])} and {percent(accuracy['max'])}",
            f"Between {lottery['network_wrong']['min']} and {lottery['network_wrong']['max']} wrong: "
            f"an accuracy between {percent(splits['min'])} and {splits['max']:.0%}",
            f"In {at_most_seven} of the {lottery['splits']} splits, at most 7 are wrong ({percent(1 - 7 / 114)} or more)",
            f"runs from {percent(reported['accuracy_ci'][0])} to {percent(reported['accuracy_ci'][1])}",
            f"it runs from {reported['sensitivity_ci'][0]:.0%} to {percent(reported['sensitivity_ci'][1])}",
            f"There the regression scores {-lottery['network_minus_logistic']['mean'] * 100:.1f} of a point more "
            f"on average. It is better in {lottery['logistic_better']} splits, the network in "
            f"{lottery['network_better']}, and they tie in {lottery['same']}",
            f"the best epoch was the {ordinal(replay['best_epoch']['mean'])} on average, "
            f"and the weights kept were those of the {ordinal(replay['last_epoch']['mean'])}",
            f"({percent(accuracy['mean'])} against {percent(replay['accuracy_best_weights']['mean'])} with the best weights)",
        ]
    )


def test_keras_itself_agrees_with_the_replay() -> None:
    keras, replay = result("keras_check"), result("replay")

    assert keras["seeds"] == replay["seeds"] and keras["split"] == replay["split"]
    assert abs(keras["wrong"]["mean"] - replay["wrong"]["mean"]) < 0.5
    assert abs(keras["wrong"]["min"] - replay["wrong"]["min"]) <= 1
    assert abs(keras["wrong"]["max"] - replay["wrong"]["max"]) <= 1
    assert abs(keras["best_epoch"]["mean"] - replay["best_epoch"]["mean"]) < 10
    assert not missing(
        [
            f"Keras gets between {keras['wrong']['min']} and {keras['wrong']['max']} of the 114 wrong, "
            f"{keras['wrong']['mean']:.1f} on average, with its best epoch around the {ordinal(keras['best_epoch']['mean'])}",
            f"The replay gets between {replay['wrong']['min']} and {replay['wrong']['max']} wrong, "
            f"{replay['wrong']['mean']:.1f} on average, with its best epoch around the {ordinal(replay['best_epoch']['mean'])}",
        ]
    )


def test_the_comparison_is_quoted_as_it_came_out() -> None:
    compare = result("compare")
    models = compare["models"]
    logistic, network, plane = models["logistic"], models["network_2020"], models["plane_1995"]
    against = network["against_logistic"]
    behind, ahead = (edge * 100 for edge in against["interval"])
    by_seed = [-seed["mean_difference"] * 100 for seed in against["by_seed"]]
    top_four = sorted((block["accuracy"]["mean"] for block in models.values()), reverse=True)[:4]

    assert compare["seeds"] == 5  # "five training seeds"
    assert 3.5 <= -against["mean_difference"] * 569 < 4.5  # "about four tumours out of 569"
    assert abs(ahead) < 0.05  # "level with it"
    assert all(seed["runs_worse"] >= 9 for seed in against["by_seed"])  # "ahead with every seed"
    # "the interval includes zero for four seeds of the five"
    assert sum(seed["interval"][1] >= 0 for seed in against["by_seed"]) == 4
    assert not missing(
        [
            f"scores {percent(logistic['accuracy']['mean'])} in cross-validation",
            f"has 1,771 and scores {percent(network['accuracy']['mean'])}, averaged over five training seeds",
            f"It scores {-against['mean_difference'] * 100:.1f} of a percentage point more than the network",
            f"by {min(by_seed):.1f} to {max(by_seed):.1f} points, and in {against['runs_worse']} of the {network['runs']} runs",
            f"between {-behind:.1f} points behind the regression and level with it",
            f"comes closest, with {percent(models['svm']['accuracy']['mean'])}",
            f"scores {percent(plane['accuracy']['mean'])} in my cross-validation",
            f"The top four are within {(top_four[0] - top_four[3]) * 100:.1f} points of each other",
        ]
    )
    assert all(
        block["against_logistic"]["interval"][1] >= 0
        for block in models.values()
        if block["accuracy"]["mean"] >= top_four[3]
    )  # "the interval of the difference to the regression reaches zero"


def test_confidence_is_quoted_as_it_came_out() -> None:
    sure = result("decisions")["calibration"]
    as_trained, restored, simple = sure["network_2020"], sure["network_best"], sure["logistic"]
    by_seed = as_trained["wrong_and_sure_per_repeat_by_seed"]
    extra = as_trained["wrong_and_sure_more_than_the_regression"]

    assert not missing(
        [
            f"Of its {as_trained['wrong_per_repeat']:.1f} mistakes per round, it makes "
            f"{as_trained['wrong_and_sure_per_repeat']:.1f} with more than 99% confidence; the logistic "
            f"regression, {simple['wrong_and_sure_per_repeat']:.1f} of {simple['wrong_per_repeat']:.1f}",
            f"about {as_trained['sure_share']:.0%} of its answers. Of its {as_trained['wrong_per_repeat']:.1f} "
            f"wrong diagnoses per round, it is sure about {as_trained['wrong_and_sure_per_repeat']:.1f} "
            f"({min(by_seed):.1f} to {max(by_seed):.1f}, depending on the seed)",
            f"restored:** {restored['wrong_and_sure_per_repeat']:.1f} of {restored['wrong_per_repeat']:.1f}",
            f"is sure about {simple['sure_share']:.0%} of its answers, and about "
            f"{simple['wrong_and_sure_per_repeat']:.1f} of its {simple['wrong_per_repeat']:.1f} mistakes",
            f"makes {extra['mean']:.1f} more confident mistakes per round than the regression",
            f"stays between {extra['interval'][0]:.1f} and {extra['interval'][1]:.1f} (95% interval)",
        ]
    )
    # '"Sure" is a choice': the order of the three models is the same for every definition.
    for level in as_trained["wrong_and_sure_per_repeat_at"]:
        counts = [
            block["wrong_and_sure_per_repeat_at"][level] for block in (simple, restored, as_trained)
        ]
        assert counts == sorted(counts)


def test_the_thresholds_are_quoted_as_they_came_out() -> None:
    cuts = result("decisions")["thresholds"]
    simple, network, restored = cuts["logistic"], cuts["network_2020"], cuts["network_best"]
    against = network["careful"]["against_logistic"]

    def alarms(block: dict[str, Any]) -> dict[str, float]:
        counts: dict[str, float] = block["careful"]["false_alarms"]
        return counts

    def median(block: dict[str, Any]) -> str:
        return f"{whole(alarms(block)['median'])} ({alarms(block)['median'] / 357:.0%})"

    by_seed = network["careful"]["median_by_seed"]
    low, high = against["ratio_of_medians_interval"]
    assert 0.8 <= low <= 1.1 and 8 <= high <= 12  # "from none to roughly ten times as many"
    assert against["share_of_redraws_with_a_higher_median"] > 0.9  # "more than nine ... out of ten"
    # "helps and does not cure it": fewer than as trained, still twice the regression's or more.
    assert alarms(network)["median"] > alarms(restored)["median"] >= 2 * alarms(simple)["median"]
    assert all(run["missed"] <= 2 for run in network["careful"]["by_run"])  # "at most 2 of the 212"
    assert not missing(
        [
            f"the network flags {whole(alarms(network)['median'])} of the 357 benign tumours and the "
            f"regression {whole(alarms(simple)['median'])}",
            f"{simple['runs']} runs for the regression, {network['runs']} for the network",
            f"cancers missed, of 212 | {simple['at_half']['missed']:.1f} | {network['at_half']['missed']:.1f} |",
            f"false alarms, of 357 | {simple['at_half']['false_alarms']:.1f} | {network['at_half']['false_alarms']:.1f} |",
            f"median of the runs | {median(simple)} | {median(network)} |",
            f"| {alarms(simple)['min']} and {alarms(simple)['max']} | "
            f"{alarms(network)['min']} and {alarms(network)['max']} |",
            f"| The highest threshold that does it, in any run | {simple['careful']['highest_threshold']:.2f} "
            f"| {network['careful']['highest_threshold']:.2f} |",
            f"in {against['runs_with_more_false_alarms']} of its {against['runs']} runs",
            f"its median is {against['lowest_ratio_by_seed']:.1f} to {against['highest_ratio_by_seed']:.1f} "
            "times the regression's",
            f"the median falls from {whole(alarms(network)['median'])} to {whole(alarms(restored)['median'])}, "
            f"still far above the regression's {whole(alarms(simple)['median'])}",
            f"run from {whole(min(by_seed))} to {whole(max(by_seed))} false alarms",
        ]
    )


def test_the_hard_cases_are_quoted_as_they_came_out() -> None:
    hard = result("decisions")["hard"]
    by_number = hard["by_number_of_models"]
    for_all = [
        entry for entry in hard["tumours"] if entry["models_usually_wrong"] == hard["contenders"]
    ]
    # Where each of them ranks among the benign tumours on the four strongest features.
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
    assert all(entry["wrong_in_share_of_all_predictions"] == 1 for entry in for_all)  # "every time"
    assert by_number["7"] == 0
    assert among_malignant < 100 / 6  # "in the lowest sixth of the malignant tumours"
    assert stands_out == [["radius error", "area error", "perimeter error"]]  # "one of the four"
    assert result("features")["a_plane_separates_all_tumours"] is True
    assert set(hard["mistakes_per_repeat_on_those_wrong_for_all"].values()) == {4.0}
    assert not missing(
        [
            f"{hard['never_wrong_for_any']} of the 569 tumours are never misdiagnosed",
            f"**{hard['never_wrong_for_any']} of the 569 tumours** are never diagnosed wrongly",
            f"**{hard['wrong_for_at_least_one']}** are wrong most of the time for at least one model; "
            f"{hard['malignant_among_them']} of them are malignant",
            f"{by_number['1']} are wrong for one model, {by_number['2']} for two, {by_number['3']} for three "
            f"and {by_number['4'] + by_number['5'] + by_number['6']} for four to six",
            f"are the worst {', '.join(strongest[:-1])} and {strongest[-1]}",
            f"({ordinal(among_benign[0][0])} to {ordinal(among_benign[0][1])} percentile of the benign tumours), "
            f"the other between the {ordinal(among_benign[1][0])} and the {ordinal(among_benign[1][1])}",
            f"between the {ordinal(among_benign[2][0])} and the {ordinal(among_benign[3][1])} percentile of the benign",
            f"of the {hard['wrong_per_model']['logistic']} tumours that the logistic regression usually gets wrong, "
            f"{hard['wrong_for_the_regression_and_usually_right_for_another_model']} are usually right",
            f"4 mistakes per round, {4 / 569 * 100:.1f} of a percentage point",
        ]
    )


def test_the_features_are_quoted_as_they_came_out() -> None:
    features = result("features")
    groups, alone = features["groups"], features["alone"]

    assert features["measurements_where_the_worst_value_says_most"] == 8  # "eight of the ten"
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
        ]
    )


def test_the_learning_curve_is_quoted_as_it_came_out() -> None:
    learning = result("learning")
    curve = {size: learning["curve"][str(size)] for size in learning["sizes"]}

    def points(interval: dict[str, float]) -> str:
        return f"{interval['mean'] * 100:.1f}"

    rows = [
        f"| {size} | {percent(point['logistic']['mean'])} | {percent(point['network_2020']['mean'])} | "
        f"{points(point['logistic_minus_network'])} points "
        f"({point['logistic_minus_network']['low'] * 100:.1f} to {point['logistic_minus_network']['high'] * 100:.1f}) |"
        for size, point in curve.items()
    ]
    twice = {size: curve[size]["logistic_minus_network_with_twice"] for size in (20, 40, 80, 160)}
    with_all = curve[160]["logistic_minus_network_with_all"]

    # "ahead at every size. None of the six intervals includes zero."
    assert all(point["logistic_minus_network"]["low"] > 0 for point in curve.values())
    # "at least as well with half the patients": ahead three times, then level.
    assert all(twice[size]["low"] > 0 for size in (20, 40, 80))
    assert twice[160]["low"] < 0 < twice[160]["high"]
    assert abs(with_all["mean"]) < 0.003  # "about where the network is with all 455"
    assert not missing(
        [
            *rows,
            f"Each point is the mean of {learning['draws']} random draws",
            f"With 20 patients it scores {points(twice[20])} points more than the network does with 40; "
            f"with 40, {points(twice[40])} more than the network with 80; "
            f"with 80, {points(twice[80])} more than the network with 160",
            f"all 455:** {percent(curve[160]['logistic']['mean'])} against "
            f"{percent(curve[455]['network_2020']['mean'])}",
        ]
    )
