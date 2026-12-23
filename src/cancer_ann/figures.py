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
from sklearn.metrics import roc_curve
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
    """Ten models on the same folds."""
    summary = read_result(results, "compare")["models"]
    names = [name for name in TITLES if name != "always_benign"]
    names.sort(key=lambda name: summary[name]["accuracy"]["mean"])
    colours = {"logistic": SIMPLE, "network_2020": NETWORK, "network_best": NETWORK}
    figure, axis = plt.subplots(figsize=(9.2, 4.9))
    figure.subplots_adjust(left=0.4, right=0.95, top=0.8, bottom=0.12)
    for position, name in enumerate(names):
        accuracy = summary[name]["accuracy"]
        colour = colours.get(name, GREY)
        axis.plot(
            [accuracy["min"], accuracy["max"]],
            [position, position],
            color=colour,
            linewidth=2.5,
            alpha=0.45,
        )
        axis.scatter([accuracy["mean"]], [position], s=95, color=colour, zorder=3)
        axis.text(
            accuracy["max"] + 0.003,
            position,
            f"{accuracy['mean']:.1%}",
            va="center",
            fontweight="bold",
        )
    short = TITLES | {"plane_1995": "Regression on the three features of 1995"}
    axis.set_yticks(range(len(names)), [short[name] for name in names])
    axis.set_xlim(0.875, 0.995)
    axis.xaxis.set_major_formatter(_percent)
    axis.set_xlabel("Accuracy on patients the model has not seen")
    axis.spines["left"].set_visible(False)
    _grid(axis)
    baseline = summary["always_benign"]["accuracy"]["mean"]
    _titles(
        figure,
        "It did not need a neural network: a logistic regression does at least as well",
        "Ten-fold cross-validation repeated ten times, the same folds for every model. Dot: mean. "
        f'Line: lowest and highest repeat.\nFor scale: always answering "benign" is right {baseline:.1%} of the time.',
    )
    return _save(figure, out, "models")


# ── 2 ──────────────────────────────────────────────────────────────────────────────────────


def labels(out: Path) -> Path:
    """The two values of the CSV's label column, by the size of the cell nuclei."""
    legacy = pd.read_csv(LEGACY_CSV)
    figure, axis = plt.subplots(figsize=(8.4, 4.2))
    figure.subplots_adjust(left=0.08, right=0.97, top=0.76, bottom=0.15)
    bins = np.linspace(6, 29, 47).tolist()
    for value, colour in ((1, BENIGN), (0, MALIGNANT)):
        axis.hist(
            legacy.loc[legacy[LEGACY_LABEL] == value, "mean radius"],
            bins=bins,
            color=colour,
            alpha=0.75,
        )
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
        21,
        "Coded 0 in the CSV\n212 tumours\nmalignant in the original file",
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
    """Missed cancers against false alarms as the threshold moves, repeat by repeat."""
    payload = read_result(results, "decisions")
    predictions = pd.read_csv(results / "predictions" / "compare.csv")
    malignant, benign, repeats = payload["malignant"], payload["benign"], payload["repeats"]
    figure, axis = plt.subplots(figsize=(8.4, 4.9))
    figure.subplots_adjust(left=0.1, right=0.96, top=0.76, bottom=0.13)
    for name, colour, label, note_at in (
        ("network_2020", NETWORK, "The 2020 network", (0.5, 0.027)),
        ("logistic", SIMPLE, "Logistic regression", (0.19, 0.04)),
    ):
        block = payload["thresholds"][name]
        for _, rows in predictions.groupby("repeat"):
            alarms, caught, _ = roc_curve(rows["truth"], rows[name], drop_intermediate=False)
            axis.plot(alarms, 1 - caught, color=colour, linewidth=0.9, alpha=0.4)
        half, careful = block["at_half"], block["careful"]
        axis.scatter(
            [half["false_alarms"] / benign],
            [half["missed"] / malignant],
            s=75,
            color=colour,
            edgecolor="white",
            linewidth=1.2,
            zorder=5,
        )
        flagged = np.array([entry["false_alarms"] for entry in careful["by_repeat"]]) / benign
        missed = np.array([entry["missed"] for entry in careful["by_repeat"]]) / malignant
        axis.scatter(
            flagged, missed, s=42, color="white", edgecolor=colour, linewidth=1.6, zorder=4
        )
        axis.annotate(
            f"{label}\n{flagged.min():.0%} to {flagged.max():.0%} of the benign flagged",
            (float(np.median(flagged)), float(np.median(missed))),
            xytext=note_at,
            ha="center",
            fontsize=9.5,
            arrowprops={"arrowstyle": "-", "color": AXIS},
        )
    axis.axhline(0.01, color=AXIS, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    axis.text(
        0.845, 0.0108, "99 of 100 cancers caught", ha="right", va="bottom", color=MUTED, fontsize=9
    )
    axis.set_xlim(0, 0.85)
    axis.set_ylim(0, 0.065)
    axis.xaxis.set_major_formatter(_percent)
    axis.yaxis.set_major_formatter(_percent)
    axis.tick_params(axis="y", colors=MUTED)
    axis.set_xlabel("Benign tumours called malignant (false alarms)")
    axis.set_ylabel("Malignant tumours missed")
    _grid(axis, "both")
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=INK,
            markersize=7,
            label="Threshold of 50%, as in 2020 (mean of the repeats)",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markerfacecolor="white",
            markeredgecolor=INK,
            markeredgewidth=1.6,
            markersize=6,
            label="Threshold that catches 99 cancers in 100 (one per repeat)",
        ),
    ]
    axis.legend(handles=handles, loc="upper right", fontsize=9.5)
    against = payload["thresholds"]["network_2020"]["careful"]["against_logistic"]
    more = against["repeats_with_more_false_alarms"]
    if more == repeats and against["lowest_ratio"] >= 2:
        needs = "needs twice the false alarms or more"
    elif more == repeats:
        needs = "needs more false alarms every time"
    else:
        needs = f"needs more false alarms in {more} of {repeats} repeats"
    _titles(
        figure,
        f"To catch 99 cancers in 100, the network {needs}",
        f"One line for each of the {_count(repeats).lower()} repeats of the cross-validation: every threshold between 0 and 1,\n"
        "on predictions for patients the model had not seen. The lower a line runs, the better.",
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
    figure, axis = plt.subplots(figsize=(8.4, 3.6))
    figure.subplots_adjust(left=0.27, right=0.95, top=0.72, bottom=0.17)
    for position, (_, block, colour) in enumerate(rows):
        total, sure = block["wrong_per_repeat"], block["wrong_and_sure_per_repeat"]
        axis.barh(position, total, height=0.58, color=colour, alpha=0.3)
        axis.barh(position, sure, height=0.58, color=colour)
        axis.text(
            total + 0.25, position, f"{sure:.1f} of {total:.1f}", va="center", fontweight="bold"
        )
    axis.set_yticks(range(len(rows)), [row[0] for row in rows])
    axis.set_xlim(0, 19)
    axis.set_xlabel("Wrong diagnoses among 569 patients (mean of ten repeats)")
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
        "Sure: a probability above 99% or below 1%. Keeping the weights of 100 epochs past the best one makes it worse.",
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
    figure, axis = plt.subplots(figsize=(8.4, 5.6))
    figure.subplots_adjust(left=0.03, right=0.97, top=0.74, bottom=0.03)
    for mask, colour in ((~tumours.malignant, BENIGN), (tumours.malignant, MALIGNANT)):
        axis.scatter(points[mask, 0], points[mask, 1], s=16, color=colour, alpha=0.55, linewidths=0)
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
            marker="o",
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
            label=f"Wrong in most repeats for some of the eight models ({len(some)})",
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
            label=f"Wrong in most repeats for all eight ({len(every)})",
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
        f"{hard['never_wrong_for_any']} of them are never diagnosed wrongly by any of the eight models, in any repeat.",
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
    figure, axis = plt.subplots(figsize=(7.6, 5.4))
    figure.subplots_adjust(left=0.23, right=0.97, top=0.76, bottom=0.03)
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
        'AUC of each feature used alone (0.5: useless, 1.0: perfect). "Worst": the mean of its three largest values.\n'
        f'A logistic regression on the ten "worst" features scores {groups["worst"]["accuracy"]["mean"]:.1%}; on all thirty, {groups["all"]["accuracy"]["mean"]:.1%}.',
    )
    return _save(figure, out, "features")


# ── 9 ──────────────────────────────────────────────────────────────────────────────────────


def learning(results: Path, out: Path) -> Path:
    """Accuracy against the number of patients trained on."""
    payload = read_result(results, "learning")
    sizes = payload["sizes"]
    figure, axis = plt.subplots(figsize=(8.4, 4.2))
    figure.subplots_adjust(left=0.09, right=0.74, top=0.76, bottom=0.15)
    for name, colour, label, shift in (
        ("logistic", SIMPLE, "Logistic regression", 0.008),
        ("network_best", NETWORK, "The 2020 network", -0.008),
    ):
        means = [payload["curve"][str(size)][name]["mean"] for size in sizes]
        axis.plot(sizes, means, color=colour, linewidth=2.2, marker="o", markersize=6)
        axis.text(
            sizes[-1] * 1.07,
            means[-1] + shift,
            f"{label}: {means[-1]:.1%}",
            va="center",
            fontsize=9.5,
        )
    axis.set_xscale("log")
    axis.set_xticks(sizes, [str(size) for size in sizes])
    axis.minorticks_off()
    axis.set_ylim(0.82, 1.0)
    axis.set_yticks([0.85, 0.9, 0.95, 1.0])
    axis.yaxis.set_major_formatter(_percent)
    axis.tick_params(axis="y", colors=MUTED)
    axis.set_xlabel("Patients used for training")
    axis.set_ylabel("Accuracy on 114 others")
    _grid(axis, "y")
    final = payload["curve"][str(sizes[-1])]["network_best"]["mean"]
    ahead = [size for size in sizes if payload["curve"][str(size)]["logistic"]["mean"] > final]
    _titles(
        figure,
        f"With {ahead[0]} patients, the regression is ahead of the network with {sizes[-1]}"
        if ahead
        else "Accuracy against the number of patients",
        f"Mean of {payload['draws']} random draws for each size. The network keeps its best weights here and,\n"
        "as in 2020, sets a quarter of its patients aside to decide when to stop.",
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
