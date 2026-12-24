"""Every figure of the README, drawn from ``results/`` and the data file."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from cancer_ann.data import LEGACY_CSV, LEGACY_LABEL, MEASUREMENTS, Tumours
from cancer_ann.experiments import read_result
from cancer_ann.models import TITLES

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, VIOLET, GREY = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#9c9c9c"
BENIGN, MALIGNANT = BLUE, ORANGE  # the diagnosis
SIMPLE, NETWORK = AQUA, VIOLET  # the logistic regression and the 2020 network
BLUES = LinearSegmentedColormap.from_list("blues", ["#eef5fe", "#84b9f3", "#257de0", "#0e3d7e"])


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 100,
            "savefig.dpi": 170,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.edgecolor": AXIS,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "legend.frameon": False,
        }
    )


def _titles(figure: Figure, title: str, subtitle: str, *, left: float = 0.02) -> None:
    """A title that states the finding and a subtitle that says what is shown."""
    height = figure.get_figheight()
    figure.text(left, 1 - 0.12 / height, title, fontsize=13, fontweight="bold", va="top", ha="left")
    figure.text(left, 1 - 0.42 / height, subtitle, fontsize=9.5, color=MUTED, va="top", ha="left")


def _save(figure: Figure, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.png"
    figure.savefig(path, facecolor="white")
    plt.close(figure)
    return path


def _grid(axis: Axes, which: Literal["both", "x", "y"] = "x") -> None:
    axis.grid(axis=which, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def _percent(value: float, _position: object = None) -> str:
    return f"{value:.0%}"


def _count(number: int) -> str:
    """Small numbers as words, for the start of a title."""
    words = ("No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten")
    return words[number] if 0 <= number < len(words) else str(number)


# ── 1 ──────────────────────────────────────────────────────────────────────────────────────


def models(results: Path, out: Path) -> Path:
    """Ten models on the same folds, each set against the logistic regression."""
    compare = read_result(results, "compare")
    summary = compare["models"]
    names = [name for name in TITLES if name != "always_benign"]
    names.sort(key=lambda name: summary[name]["accuracy"]["mean"])
    colours = {"logistic": SIMPLE, "network_2020": NETWORK, "network_best": NETWORK}
    reference = summary["logistic"]["accuracy"]["mean"]
    figure, axis = plt.subplots(figsize=(9.2, 5.0))
    figure.subplots_adjust(left=0.4, right=0.95, top=0.79, bottom=0.12)
    axis.axvline(reference, color=SIMPLE, linewidth=1.2, alpha=0.7, zorder=1)
    for position, name in enumerate(names):
        accuracy = summary[name]["accuracy"]["mean"]
        colour = colours.get(name, GREY)
        low, high = (reference + edge for edge in summary[name]["against_logistic"]["interval"])
        if name != "logistic":
            axis.plot([low, high], [position, position], color=colour, linewidth=2.5, alpha=0.45)
        axis.scatter([accuracy], [position], s=95, color=colour, zorder=3)
        axis.text(
            max(high, accuracy) + 0.004,
            position,
            f"{accuracy:.1%}",
            va="center",
            fontweight="bold",
        )
    short = TITLES | {"plane_1995": "Regression on the three features of 1995"}
    axis.set_yticks(range(len(names)), [short[name] for name in names])
    axis.set_xlim(0.86, 1.006)
    axis.set_xticks([0.88, 0.9, 0.92, 0.94, 0.96, 0.98, 1.0])
    axis.xaxis.set_major_formatter(_percent)
    axis.set_xlabel("Accuracy on patients the model has not seen")
    axis.spines["left"].set_visible(False)
    _grid(axis)
    baseline = summary["always_benign"]["accuracy"]["mean"]
    _titles(
        figure,
        "It did not need a neural network: a logistic regression does at least as well",
        "Ten-fold cross-validation repeated ten times, the same folds for every model. Dot: mean accuracy. Line: the 95% interval\n"
        "of the difference to the logistic regression, from drawing the 569 tumours again. A line that crosses the vertical one\n"
        f'means no difference can be shown. For scale: always answering "benign" is right {baseline:.1%} of the time.',
    )
    return _save(figure, out, "models")


# ── 2 ──────────────────────────────────────────────────────────────────────────────────────


def labels(out: Path) -> Path:
    """The two values of the CSV's label column, by the size of the cell nuclei."""
    legacy = pd.read_csv(LEGACY_CSV)
    figure, axis = plt.subplots(figsize=(8.4, 4.2))
    figure.subplots_adjust(left=0.08, right=0.97, top=0.76, bottom=0.15)
    bins = np.linspace(6, 29, 47).tolist()
    # Hatching and outlines, so that the two groups can be told apart without colour.
    for value, colour, hatch in ((1, BENIGN, None), (0, MALIGNANT, "////")):
        radius = legacy.loc[legacy[LEGACY_LABEL] == value, "mean radius"]
        axis.hist(radius, bins=bins, color=colour, alpha=0.7, hatch=hatch, edgecolor="white")
        axis.hist(radius, bins=bins, histtype="step", color=INK, linewidth=0.9)
    axis.text(
        15.6,
        44,
        "Coded 1 in the CSV\n357 tumours\nbenign in the original file",
        color=INK,
        fontsize=9.5,
        va="top",
    )
    axis.text(
        19.5,
        25,
        "Coded 0 in the CSV (hatched)\n212 tumours\nmalignant in the original file",
        color=INK,
        fontsize=9.5,
        va="top",
    )
    axis.set_xlabel("Mean radius of the cell nuclei")
    axis.set_ylabel("Tumours")
    axis.tick_params(axis="y", colors=MUTED)
    _grid(axis, "y")
    _titles(
        figure,
        "The column is called benign_0__mal_1. The data say the opposite",
        "The tumours coded 0 have the large nuclei. In the original file, every one of them is marked M, malignant.",
    )
    return _save(figure, out, "labels")


# ── 3 ──────────────────────────────────────────────────────────────────────────────────────


def training(results: Path, out: Path) -> Path:
    """One training run of the 2020 recipe: where it was best, and where it stopped."""
    history = pd.read_csv(results / "curves" / "replay_seed0.csv")
    run = read_result(results, "replay")["runs"][0]
    figure, axis = plt.subplots(figsize=(8.4, 4.2))
    figure.subplots_adjust(left=0.09, right=0.8, top=0.76, bottom=0.15)
    axis.plot(history["epoch"], history["loss"], color=GREY, linewidth=2)
    axis.plot(history["epoch"], history["val_loss"], color=INK, linewidth=2)
    last = history.iloc[-1]
    axis.text(last["epoch"] + 4, last["loss"], "Training", color=MUTED, va="center")
    axis.text(last["epoch"] + 4, last["val_loss"], "Validation", va="center", fontweight="bold")
    best = history.loc[history["epoch"] == run["best_epoch"]].iloc[0]
    axis.scatter([best["epoch"]], [best["val_loss"]], s=70, color=SIMPLE, zorder=4)
    axis.annotate(
        f"Best: epoch {run['best_epoch']}",
        (best["epoch"], best["val_loss"]),
        xytext=(best["epoch"] - 8, best["val_loss"] + 0.13),
        arrowprops={"arrowstyle": "-", "color": AXIS},
        ha="center",
    )
    axis.scatter([last["epoch"]], [last["val_loss"]], s=70, color=NETWORK, zorder=4)
    axis.annotate(
        f"Kept: epoch {run['last_epoch']}",
        (last["epoch"], last["val_loss"]),
        xytext=(last["epoch"] - 22, last["val_loss"] + 0.2),
        arrowprops={"arrowstyle": "-", "color": AXIS},
        ha="center",
    )
    axis.set_ylim(0, 0.72)
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss")
    axis.tick_params(axis="y", colors=MUTED)
    _grid(axis, "y")
    _titles(
        figure,
        "Early stopping kept the weights of 100 epochs past the best one",
        "One replay of the 2020 recipe. Keras' EarlyStopping returns the last weights unless restore_best_weights is set.",
    )
    return _save(figure, out, "training")


# ── 4 ──────────────────────────────────────────────────────────────────────────────────────


def lottery(results: Path, out: Path) -> Path:
    """How many of 114 test patients the same recipe gets wrong, run after run."""
    replay = read_result(results, "replay")
    splits = pd.read_csv(results / "curves" / "lottery.csv")
    wrong_by_split = ((1 - splits["network_accuracy"]) * 114).round().astype(int)
    wrong_by_seed = pd.Series(
        [run["last"]["missed"] + run["last"]["false_alarms"] for run in replay["runs"]]
    )
    top = int(max(wrong_by_split.max(), wrong_by_seed.max()))
    figure, (upper, lower) = plt.subplots(2, 1, figsize=(8.4, 5.4), sharex=True)
    figure.subplots_adjust(left=0.09, right=0.97, top=0.78, bottom=0.11, hspace=0.42)
    panels = (
        (
            upper,
            wrong_by_seed,
            NETWORK,
            f"The split of 2020, trained with {len(wrong_by_seed)} different random seeds",
        ),
        (
            lower,
            wrong_by_split,
            GREY,
            f"{len(wrong_by_split)} different splits of the same 569 patients, each trained with its own seed",
        ),
    )
    for axis, wrong, colour, label in panels:
        counts = wrong.value_counts().reindex(range(top + 1), fill_value=0)
        axis.bar(counts.index, counts.to_numpy(), width=0.62, color=colour)
        for position, count in counts.items():
            if count:
                axis.text(
                    position, count + counts.max() * 0.03, str(count), ha="center", fontsize=9
                )
        axis.set_title(label, fontsize=10, loc="left", color=INK)
        axis.set_ylim(0, counts.max() * 1.3)
        axis.set_yticks([])
        axis.spines["left"].set_visible(False)
        axis.plot(
            [3, 3],
            [counts.loc[3] + counts.max() * 0.14, counts.max() * 1.3],
            color=INK,
            linewidth=1,
            linestyle=(0, (4, 3)),
        )
    upper.text(
        5.6,
        upper.get_ylim()[1] * 0.8,
        "Dashed line: the run of the 2020 notebook\n(3 wrong, 97.4%)",
        fontsize=9,
        color=INK,
    )
    lower.set_xticks(range(top + 1))
    lower.set_xlabel("Test patients diagnosed wrongly, out of 114")
    _titles(
        figure,
        "The 97% was one draw from a wide range",
        "The same network, data and settings as in 2020. The seed of the training sets the starting weights,\n"
        "the order of the batches and the dropout.",
    )
    return _save(figure, out, "lottery")


# ── 5 ──────────────────────────────────────────────────────────────────────────────────────


def thresholds(results: Path, out: Path) -> Path:
    """Missed cancers against false alarms as the threshold moves, and what caution costs."""
    payload = read_result(results, "decisions")
    malignant, benign, seeds = payload["malignant"], payload["benign"], payload["seeds"]
    rows = (
        ("logistic", SIMPLE, "o", "Logistic regression"),
        ("network_2020", NETWORK, "s", "The 2020 network"),
    )
    figure, (upper, lower) = plt.subplots(
        2, 1, figsize=(8.4, 6.4), sharex=True, gridspec_kw={"height_ratios": [2.7, 1]}
    )
    figure.subplots_adjust(left=0.2, right=0.96, top=0.81, bottom=0.09, hspace=0.3)
    medians = {}
    for position, (name, colour, marker, label) in enumerate(rows):
        block = payload["thresholds"][name]
        # What it costs to miss no more than so many cancers: the median run, and the middle half.
        missed = np.array(block["trade_off"]["missed"]) / malignant
        cost = {
            key: np.array(values) / benign
            for key, values in block["trade_off"]["false_alarms"].items()
        }
        upper.fill_betweenx(
            missed,
            cost["lower_quartile"],
            cost["upper_quartile"],
            color=colour,
            alpha=0.2,
            linewidth=0,
        )
        upper.plot(cost["median"], missed, color=colour, linewidth=2.2)
        upper.scatter(
            [block["at_half"]["false_alarms"] / benign],
            [block["at_half"]["missed"] / malignant],
            s=80,
            marker=marker,
            color=colour,
            edgecolor="white",
            linewidth=1.2,
            zorder=5,
            label=f"{label}, at the threshold of 50%",
        )
        # One mark per run; the seeds of the network sit in rows of their own.
        runs = block["careful"]["by_run"]
        spread = 0.0 if len(runs) == payload["repeats"] else 0.56
        height = [position + spread * (run["seed"] / max(seeds - 1, 1) - 0.5) for run in runs]
        lower.scatter(
            [run["false_alarms"] / benign for run in runs],
            height,
            s=26,
            marker=marker,
            color="white",
            edgecolor=colour,
            linewidth=1.3,
            zorder=3,
        )
        medians[name] = block["careful"]["false_alarms"]["median"]
        lower.plot(
            [medians[name] / benign] * 2, [position - 0.42, position + 0.42], color=INK, linewidth=2
        )
        lower.text(
            medians[name] / benign,
            position - 0.5,
            f"median {medians[name] / benign:.0%}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    upper.axhline(0.01, color=AXIS, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    upper.text(
        0.915, 0.0108, "99 of 100 cancers caught", ha="right", va="bottom", color=MUTED, fontsize=9
    )
    upper.set_xlim(0, 0.92)
    upper.set_ylim(0, 0.065)
    upper.yaxis.set_major_formatter(_percent)
    upper.tick_params(axis="y", colors=MUTED)
    upper.set_ylabel("Malignant tumours missed")
    upper.legend(loc="upper right", fontsize=9.5)
    _grid(upper, "both")
    lower.set_ylim(1.55, -0.75)
    lower.set_yticks([0, 1], [f"{label}" for _, _, _, label in rows])
    lower.set_title(
        "Run by run, at the threshold that still catches 99 cancers in 100",
        fontsize=10,
        loc="left",
        color=INK,
    )
    lower.xaxis.set_major_formatter(_percent)
    lower.set_xlabel("Benign tumours called malignant (false alarms)")
    lower.spines["left"].set_visible(False)
    _grid(lower, "x")
    _titles(
        figure,
        f"For 99 cancers in 100, the network raises {int(medians['network_2020'] + 0.5)} false alarms; the regression, {int(medians['logistic'] + 0.5)}",
        f"Medians of the runs, out of {benign} benign tumours. A run is a repeat of the cross-validation with one of the network's\n"
        f"{_count(seeds).lower()} training seeds. Above: what it costs to miss fewer cancers; line: the median run, band: the middle half of the runs.",
    )
    return _save(figure, out, "thresholds")


# ── 6 ──────────────────────────────────────────────────────────────────────────────────────


def confidence(results: Path, out: Path) -> Path:
    """Of the mistakes each model makes, how many it made while more than 99% sure."""
    calibration = read_result(results, "decisions")["calibration"]
    rows = [
        ("Logistic regression", calibration["logistic"], SIMPLE),
        ("The 2020 network,\nbest weights restored", calibration["network_best"], NETWORK),
        ("The 2020 network,\nas trained in 2020", calibration["network_2020"], NETWORK),
    ]
    figure, axis = plt.subplots(figsize=(8.4, 3.9))
    figure.subplots_adjust(left=0.27, right=0.95, top=0.69, bottom=0.16)
    for position, (_, block, colour) in enumerate(rows):
        total, sure = block["wrong_per_repeat"], block["wrong_and_sure_per_repeat"]
        axis.barh(position, total, height=0.58, color=colour, alpha=0.3)
        axis.barh(position, sure, height=0.58, color=colour)
        by_seed = block["wrong_and_sure_per_repeat_by_seed"]
        if len(by_seed) > 1:  # the lowest and the highest of the training seeds
            axis.plot([min(by_seed), max(by_seed)], [position, position], color=INK, linewidth=1.6)
        axis.text(
            total + 0.25, position, f"{sure:.1f} of {total:.1f}", va="center", fontweight="bold"
        )
    axis.set_yticks(range(len(rows)), [row[0] for row in rows])
    axis.set_xlim(0, 19)
    axis.set_xlabel("Wrong diagnoses among 569 patients, per round")
    axis.spines["left"].set_visible(False)
    _grid(axis)
    handles = [
        Rectangle((0, 0), 1, 1, color=INK, label="Wrong, and more than 99% sure"),
        Rectangle((0, 0), 1, 1, color=INK, alpha=0.3, label="Wrong, less sure"),
    ]
    axis.legend(
        handles=handles, loc="lower left", bbox_to_anchor=(-0.38, 1.0), ncols=2, fontsize=9.5
    )
    _titles(
        figure,
        "When the 2020 network is wrong, it is often more than 99% sure",
        "Sure: a probability above 99% or below 1%. Keeping the weights of 100 epochs past the best one makes it worse.\n"
        "Black line: the lowest and the highest of the network's training seeds.",
    )
    return _save(figure, out, "confidence")


# ── 7 ──────────────────────────────────────────────────────────────────────────────────────


def hard_cases(tumours: Tumours, results: Path, out: Path) -> Path:
    """All 569 tumours on a map, with the ones the models get wrong."""
    hard = read_result(results, "decisions")["hard"]
    points = PCA(n_components=2).fit_transform(StandardScaler().fit_transform(tumours.x))
    some = [
        entry["sample"]
        for entry in hard["tumours"]
        if entry["models_usually_wrong"] < hard["contenders"]
    ]
    every = [
        entry["sample"]
        for entry in hard["tumours"]
        if entry["models_usually_wrong"] == hard["contenders"]
    ]
    always = all(
        entry["wrong_in_share_of_all_predictions"] == 1
        for entry in hard["tumours"]
        if entry["models_usually_wrong"] == hard["contenders"]
    )
    figure, axis = plt.subplots(figsize=(8.4, 5.6))
    figure.subplots_adjust(left=0.03, right=0.97, top=0.74, bottom=0.03)
    for mask, colour, marker, size in (
        (~tumours.malignant, BENIGN, "o", 16),
        (tumours.malignant, MALIGNANT, "^", 22),
    ):
        axis.scatter(
            points[mask, 0],
            points[mask, 1],
            s=size,
            marker=marker,
            color=colour,
            alpha=0.6,
            linewidths=0,
        )
    axis.scatter(
        points[some, 0], points[some, 1], s=70, facecolors="none", edgecolors=MUTED, linewidths=1.1
    )
    axis.scatter(
        points[every, 0], points[every, 1], s=110, facecolors="none", edgecolors=INK, linewidths=2.2
    )
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=BENIGN,
            markersize=6,
            label=f"Benign ({int((~tumours.malignant).sum())})",
        ),
        Line2D(
            [],
            [],
            marker="^",
            linestyle="",
            color=MALIGNANT,
            markersize=6,
            label=f"Malignant ({int(tumours.malignant.sum())})",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markerfacecolor="none",
            markeredgecolor=MUTED,
            markersize=8,
            label=f"Wrong most of the time for some of the eight models ({len(some)})",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markerfacecolor="none",
            markeredgecolor=INK,
            markeredgewidth=2.2,
            markersize=9,
            label=f"Wrong {'every time' if always else 'most of the time'} for all eight ({len(every)})",
        ),
    ]
    axis.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncols=2, fontsize=9.5)
    cancers = hard["malignant_among_wrong_for_all"] == len(every)
    _titles(
        figure,
        f"{_count(len(every))} cancers are missed by all eight models"
        if cancers
        else f"{_count(len(every))} tumours are misdiagnosed by all eight models",
        "All 569 tumours, placed by their 30 measurements (the two main directions of variation).\n"
        f"{hard['never_wrong_for_any']} of them are never diagnosed wrongly by any of the eight models, in any run.",
    )
    return _save(figure, out, "hard-cases")


# ── 8 ──────────────────────────────────────────────────────────────────────────────────────


def features(results: Path, out: Path) -> Path:
    """What each of the thirty features can do alone."""
    payload = read_result(results, "features")
    alone = payload["alone"]
    columns = (
        ("mean", "mean {}", "Mean"),
        ("error", "{} error", "Standard error"),
        ("worst", "worst {}", "Worst"),
    )
    order = sorted(
        MEASUREMENTS,
        key=lambda name: -max(alone[pattern.format(name)]["auc"] for _, pattern, _ in columns),
    )
    values = np.array(
        [[alone[pattern.format(name)]["auc"] for _, pattern, _ in columns] for name in order]
    )
    figure, axis = plt.subplots(figsize=(7.6, 5.7))
    figure.subplots_adjust(left=0.23, right=0.97, top=0.74, bottom=0.03)
    axis.imshow(values, cmap=BLUES, vmin=0.5, vmax=1.0, aspect="auto")
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            axis.text(
                column,
                row,
                f"{values[row, column]:.2f}",
                ha="center",
                va="center",
                color="white" if values[row, column] > 0.8 else INK,
                fontsize=9.5,
            )
    axis.set_xticks(range(3), [title for _, _, title in columns])
    axis.xaxis.tick_top()
    axis.tick_params(axis="x", colors=INK)
    axis.set_yticks(range(len(order)), [name.capitalize() for name in order])
    for spine in axis.spines.values():
        spine.set_visible(False)
    groups = payload["groups"]
    _titles(
        figure,
        'Ten of the thirty features are enough: the "worst" values',
        "AUC of each feature used alone, whichever way it points (0.5: useless, 1.0: perfect).\n"
        '"Worst": the mean of the three largest values of a measurement in the sample.\n'
        f'A logistic regression on the ten "worst" features scores {groups["worst"]["accuracy"]["mean"]:.1%}; on all thirty, {groups["all"]["accuracy"]["mean"]:.1%}.',
    )
    return _save(figure, out, "features")


# ── 9 ──────────────────────────────────────────────────────────────────────────────────────


def learning(results: Path, out: Path) -> Path:
    """Accuracy against the number of patients trained on."""
    payload = read_result(results, "learning")
    sizes, curve = payload["sizes"], payload["curve"]
    figure, axis = plt.subplots(figsize=(8.4, 4.4))
    figure.subplots_adjust(left=0.09, right=0.74, top=0.74, bottom=0.14)
    for name, colour, marker, label, shift in (
        ("logistic", SIMPLE, "o", "Logistic regression", 0.007),
        ("network_2020", NETWORK, "s", "The 2020 network", -0.007),
    ):
        points = [curve[str(size)][name] for size in sizes]
        axis.fill_between(
            sizes,
            [point["low"] for point in points],
            [point["high"] for point in points],
            color=colour,
            alpha=0.22,
            linewidth=0,
        )
        axis.plot(
            sizes,
            [point["mean"] for point in points],
            color=colour,
            linewidth=2.2,
            marker=marker,
            markersize=6,
        )
        axis.text(
            sizes[-1] * 1.07,
            points[-1]["mean"] + shift,
            f"{label}: {points[-1]['mean']:.1%}",
            va="center",
            fontsize=9.5,
        )
    axis.set_xscale("log")
    axis.set_xticks(sizes, [str(size) for size in sizes])
    axis.minorticks_off()
    axis.set_ylim(0.85, 1.0)
    axis.set_yticks([0.85, 0.9, 0.95, 1.0])
    axis.yaxis.set_major_formatter(_percent)
    axis.tick_params(axis="y", colors=MUTED)
    axis.set_xlabel("Patients used for training")
    axis.set_ylabel(f"Accuracy on {payload['test_size']} others")
    _grid(axis, "y")
    always = all(curve[str(size)]["logistic_minus_network"]["low"] > 0 for size in sizes)
    _titles(
        figure,
        "With the same patients, the regression is ahead at every size"
        if always
        else "Accuracy against the number of patients",
        f"Mean of {payload['draws']} random draws. Both models learn from the same patients and are tested on the same {payload['test_size']}\n"
        "others. Band: the 95% interval of that mean. As in 2020, the network sets a quarter of its patients\n"
        "aside to decide when to stop.",
    )
    return _save(figure, out, "learning")


def draw_all(tumours: Tumours, results: Path, out: Path) -> list[Path]:
    _style()
    drawn: list[Any] = [
        models(results, out),
        labels(out),
        training(results, out),
        lottery(results, out),
        thresholds(results, out),
        confidence(results, out),
        hard_cases(tumours, results, out),
        features(results, out),
        learning(results, out),
    ]
    return drawn
