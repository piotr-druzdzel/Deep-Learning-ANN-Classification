"""The prose of the README quotes its numbers by hand. Here they are read out of ``results/``
again, so that a new run of the experiments cannot leave an old number standing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cancer_ann import evaluate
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


def test_seeds_and_splits_are_quoted_as_they_came_out() -> None:
    seeds, splits = result("seeds"), result("splits")
    wrong, accuracy = seeds["wrong"], seeds["accuracy"]
    spread, counts = splits["network_accuracy"], splits["network_wrong"]["counts"]
    at_most_seven = sum(count for patients, count in counts.items() if int(patients) <= 7)
    low, high = evaluate.wilson_interval(111, 114)

    assert not missing(
        [
            f"gets between {wrong['min']} and {wrong['max']} of them wrong",
            f"it scores between {spread['min']:.0%} and {spread['max']:.0%}",
            f"Between {wrong['min']} and {wrong['max']} of the 114 test patients are diagnosed wrongly: "
            f"an accuracy between {percent(accuracy['min'])} and {percent(accuracy['max'])}",
            f"Between {splits['network_wrong']['min']} and {splits['network_wrong']['max']} wrong: "
            f"an accuracy between {percent(spread['min'])} and {spread['max']:.0%}",
            f"In {at_most_seven} of the {splits['splits']} splits, at most 7 are wrong ({percent(1 - 7 / 114)} or more)",
            f"111 right out of 114 has a 95% confidence interval from {percent(low)} to {percent(high)}",
            f"the best epoch is the {ordinal(seeds['best_epoch']['mean'])} on average, "
            f"and training stops at the {ordinal(seeds['last_epoch']['mean'])}",
            f"the same network gets {wrong['min']} to {wrong['max']} of 114 patients wrong",
        ]
    )


def test_the_comparison_is_quoted_as_it_came_out() -> None:
    compare = result("compare")
    models = compare["models"]
    logistic, plane = models["logistic"], models["plane_1995"]
    five, one = models["ensemble"], models["network_best"]
    behind, ahead = (edge * 100 for edge in five["against_logistic"]["interval"])
    by_seed = [-seed["mean_difference"] * 100 for seed in one["against_logistic"]["by_seed"]]
    top_four = sorted((block["accuracy"]["mean"] for block in models.values()), reverse=True)[:4]

    assert compare["seeds"] == 5  # "five training seeds"
    assert behind < 0 < ahead  # "are level"
    assert 0 <= one["against_logistic"]["interval"][1] < 0.0005  # "reaches zero only just"
    # "No model scores higher than the simplest one that looks at all the features."
    assert logistic["accuracy"]["mean"] == max(
        block["accuracy"]["mean"] for block in models.values()
    )
    assert not missing(
        [
            f"**{percent(five['accuracy']['mean'])} accuracy** for five averaged networks",
            f"A single network scores {percent(one['accuracy']['mean'])}.",
            f"**A logistic regression scores {percent(logistic['accuracy']['mean'])}.** Between it and the "
            f"averaged networks lie {-five['against_logistic']['mean_difference'] * 100:.1f} points",
            f"The regression scores {-five['against_logistic']['mean_difference'] * 100:.1f} of a percentage point more",
            f"between {-behind:.1f} points behind it and {ahead:.1f} ahead",
            f"**A single network is {-one['against_logistic']['mean_difference'] * 100:.1f} points behind the "
            f"regression**, with each of the five seeds ({min(by_seed):.1f} to {max(by_seed):.1f} points) and in "
            f"{one['against_logistic']['runs_worse']} of its {one['runs']} runs",
            f"scores {percent(plane['accuracy']['mean'])} in my cross-validation",
            f"The top four are within {(top_four[0] - top_four[3]) * 100:.1f} points of each other",
        ]
    )
    assert all(
        block["against_logistic"]["interval"][1] >= 0
        for block in models.values()
        if block["accuracy"]["mean"] >= top_four[3]
    )  # "the interval of the difference to the regression reaches zero"


def test_the_two_steps_are_quoted_as_they_came_out() -> None:
    models = result("compare")["models"]
    decisions = result("decisions")
    sure, cuts = decisions["calibration"], decisions["thresholds"]

    def row(title: str, name: str) -> str:
        return (
            f"| {title} | {percent(models[name]['accuracy']['mean'])} | "
            f"{sure[name]['wrong_and_sure_per_repeat']:.1f} | "
            f"{whole(cuts[name]['careful']['false_alarms']['median'])} |"
        )

    confident = [
        sure[name]["wrong_and_sure_per_repeat"]
        for name in ("network_last", "network_best", "ensemble")
    ]
    assert confident == sorted(confident, reverse=True)  # each step lowers it
    assert not missing(
        [
            row("One network, weights of the last epoch", "network_last"),
            row("One network, best weights kept", "network_best"),
            row("Five networks, averaged", "ensemble"),
            row("Logistic regression, for comparison", "logistic"),
            f"fall from {confident[0]:.1f} per round to {confident[1]:.1f} and then to {confident[2]:.1f}",
        ]
    )


def test_the_thresholds_are_quoted_as_they_came_out() -> None:
    cuts = result("decisions")["thresholds"]
    simple, five, one = cuts["logistic"], cuts["ensemble"], cuts["network_best"]
    columns = (simple, five, one)

    def alarms(block: dict[str, Any]) -> dict[str, float]:
        counts: dict[str, float] = block["careful"]["false_alarms"]
        return counts

    def median(block: dict[str, Any]) -> str:
        return f"{whole(alarms(block)['median'])} ({alarms(block)['median'] / 357:.0%})"

    def cells(values: list[str]) -> str:
        return " | ".join(values)

    low, high = five["careful"]["against_logistic"]["ratio_of_medians_interval"]
    by_seed = one["careful"]["median_by_seed"]
    assert all(run["missed"] <= 2 for block in columns for run in block["careful"]["by_run"])
    assert round(one["careful"]["against_logistic"]["ratio_of_medians"]) == 3  # "three times"
    assert 0.4 <= alarms(five)["median"] / alarms(one)["median"] <= 0.6  # "halves the cost"
    assert low < 1 < high  # "cannot be told apart"
    # "miss the fewest cancers, and pay for it with more false alarms than the regression"
    assert five["at_half"]["missed"] == min(block["at_half"]["missed"] for block in columns)
    assert five["at_half"]["false_alarms"] > simple["at_half"]["false_alarms"]
    assert not missing(
        [
            f"{whole(alarms(simple)['median'])} of the 357 benign tumours for the regression, "
            f"{whole(alarms(five)['median'])} for the averaged networks, "
            f"{whole(alarms(one)['median'])} for a single network",
            "cancers missed, of 212 | "
            + cells([f"{block['at_half']['missed']:.1f}" for block in columns]),
            "false alarms, of 357 | "
            + cells([f"{block['at_half']['false_alarms']:.1f}" for block in columns]),
            "median of the runs | " + cells([median(block) for block in columns]),
            "in a run | "
            + cells([f"{alarms(block)['min']} and {alarms(block)['max']}" for block in columns]),
            f"from {whole(alarms(one)['median'])} false alarms to {whole(alarms(five)['median'])}",
            f"the ratio of their medians runs from {low:.1f} to {high:.1f} (95% interval)",
            f"miss the fewest cancers**, {five['at_half']['missed']:.1f} of 212",
            f"run from {whole(min(by_seed))} to {whole(max(by_seed))} false alarms for a single network",
        ]
    )


def test_confidence_is_quoted_as_it_came_out() -> None:
    sure = result("decisions")["calibration"]
    last, best, five, simple = (
        sure[name] for name in ("network_last", "network_best", "ensemble", "logistic")
    )
    by_seed = last["wrong_and_sure_per_repeat_by_seed"]
    extra, extra_of_five = (
        block["wrong_and_sure_more_than_the_regression"] for block in (last, five)
    )

    assert abs(extra_of_five["interval"][0]) < 0.05  # "its interval starts at zero"
    assert not missing(
        [
            f"is sure about {last['sure_share']:.0%} of its answers. Of its {last['wrong_per_repeat']:.1f} "
            f"wrong diagnoses per round, it is sure about {last['wrong_and_sure_per_repeat']:.1f} "
            f"({min(by_seed):.1f} to {max(by_seed):.1f}, depending on the seed)",
            f"kept:** {best['wrong_and_sure_per_repeat']:.1f} of {best['wrong_per_repeat']:.1f}",
            f"averaged:** {five['wrong_and_sure_per_repeat']:.1f} of {five['wrong_per_repeat']:.1f}",
            f"is sure about {simple['sure_share']:.0%} of its answers, and about "
            f"{simple['wrong_and_sure_per_repeat']:.1f} of its {simple['wrong_per_repeat']:.1f} mistakes",
            f"makes {extra['mean']:.1f} more confident mistakes per round than the regression",
            f"stays between {extra['interval'][0]:.1f} and {extra['interval'][1]:.1f} (95% interval)",
            f"For the averaged networks the difference is {extra_of_five['mean']:.1f}",
        ]
    )
    # '"Sure" is a choice': with every definition the single networks stay well above the regression.
    for level, count in simple["wrong_and_sure_per_repeat_at"].items():
        assert best["wrong_and_sure_per_repeat_at"][level] > 1.5 * count
        assert last["wrong_and_sure_per_repeat_at"][level] > 1.5 * count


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

    assert hard["contenders"] == 8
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
            f"{hard['never_wrong_for_any']} of the 569 tumours are never misdiagnosed by any of eight models",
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
        f"| {size} | {percent(point['logistic']['mean'])} | {percent(point['network_best']['mean'])} | "
        f"{points(point['logistic_minus_network'])} points "
        f"({point['logistic_minus_network']['low'] * 100:.1f} to {point['logistic_minus_network']['high'] * 100:.1f}) |"
        for size, point in curve.items()
    ]
    twice = {size: curve[size]["logistic_minus_network_with_twice"] for size in (20, 40, 80, 160)}

    # "ahead at every size. None of the six intervals includes zero."
    assert all(point["logistic_minus_network"]["low"] > 0 for point in curve.values())
    assert all(
        interval["low"] > 0 for interval in twice.values()
    )  # "better with half the patients"
    # "With 160 patients it is where the network is with all 455"
    assert abs(curve[160]["logistic_minus_network_with_all"]["mean"]) < 0.003
    assert percent(curve[160]["logistic"]["mean"]) == percent(curve[455]["network_best"]["mean"])
    assert not missing(
        [
            *rows,
            f"Each point is the mean of {learning['draws']} random draws",
            f"With 20 patients it scores {points(twice[20])} points more than the network does with 40; "
            f"with 40, {points(twice[40])} more than the network with 80; "
            f"with 80, {points(twice[80])} more than the network with 160; "
            f"with 160, {points(twice[160])} more than the network with 320",
            f"all 455:** {percent(curve[160]['logistic']['mean'])}.",
        ]
    )
