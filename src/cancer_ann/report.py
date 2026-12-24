"""The results tables of the README, generated from ``results/`` so that they cannot drift.

``cancer-ann report`` rewrites the text between the two markers in the README.
``cancer-ann report --check`` fails if that text is not what the results say; CI runs it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cancer_ann.experiments import read_result
from cancer_ann.models import TITLES

START = "<!-- results:start -->"
END = "<!-- results:end -->"
GROUPS = {
    "all": "All thirty features",
    "worst": 'The ten "worst" values',
    "plane_1995": "The three features chosen in 1995",
    "mean": "The ten means",
    "size": "Size only: radius, perimeter, area (mean and worst)",
    "error": "The ten standard errors",
    "worst_perimeter": "One feature: the worst perimeter",
}


def _row(
    title: str, block: dict[str, Any], *, extra: str | None = None, last: str | None = None
) -> str:
    cells = [
        title,
        *([extra] if extra is not None else []),
        f"{block['accuracy']['mean'] * 100:.1f}%",
        f"{block['missed']['mean']:.1f}",
        f"{block['false_alarms']['mean']:.1f}",
        f"{block['auc']['mean']:.3f}",
        *([last] if last is not None else []),
    ]
    return "| " + " | ".join(cells) + " |"


def _signed(points: float) -> str:
    """A difference in percentage points: a real minus sign, and no sign on a zero."""
    text = f"{points:+.1f}"
    return "0.0" if text in {"+0.0", "-0.0"} else text.replace("-", "\u2212")


def _against(block: dict[str, Any]) -> str:
    """The difference in accuracy to the logistic regression, with its interval."""
    against = block["against_logistic"]
    low, high = (edge * 100 for edge in against["interval"])
    return f"{_signed(against['mean_difference'] * 100)} ({_signed(low)} to {_signed(high)})"


def models_table(results: Path) -> str:
    """Every model of the comparison, best first."""
    summary = read_result(results, "compare")["models"]
    names = sorted(TITLES, key=lambda name: -summary[name]["accuracy"]["mean"])
    lines = [
        "| Model | Accuracy | Cancers missed, of 212 | False alarms, of 357 | AUC | Against the regression |",
        "|:---|---:|---:|---:|---:|---:|",
    ]
    for name in names:
        ours = name.startswith("network") or name == "ensemble"
        title = f"**{TITLES[name]}**" if ours else TITLES[name]
        last = "" if name == "logistic" else _against(summary[name])
        lines.append(_row(title, summary[name], last=last))
    return "\n".join(lines)


def features_table(results: Path) -> str:
    """A logistic regression on groups of features, best first."""
    groups = read_result(results, "features")["groups"]
    names = sorted(GROUPS, key=lambda name: -groups[name]["accuracy"]["mean"])
    lines = [
        "| Logistic regression on | Features | Accuracy | Cancers missed, of 212 | False alarms, of 357 | AUC |",
        "|:---|---:|---:|---:|---:|---:|",
    ]
    lines += [
        _row(GROUPS[name], groups[name], extra=str(groups[name]["features"])) for name in names
    ]
    return "\n".join(lines)


def block(results: Path) -> str:
    return (
        "Every model is trained and tested 100 times on the same folds (ten-fold "
        "cross-validation, repeated ten times). The network is trained five times on every fold, "
        "with five seeds: the two single-network rows are means over all of them, and the "
        "averaged row is the mean of the five networks' answers. The last column is the "
        "difference in accuracy to the logistic regression, in percentage points, with the "
        "interval that 95% of ten thousand redraws of the 569 tumours fall in.\n\n"
        f"{models_table(results)}\n\n"
        "The same test for a logistic regression that is given only some of the features:\n\n"
        f"{features_table(results)}"
    )


def update_readme(readme: Path, results: Path, *, check: bool = False) -> bool:
    """Put the tables between the markers. Returns whether the README differed from the results."""
    text = readme.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise ValueError(f"{readme} has no {START} ... {END} block")
    before, rest = text.split(START, 1)
    _, after = rest.split(END, 1)
    updated = f"{before}{START}\n{block(results)}\n{END}{after}"
    if updated == text:
        return False
    if not check:
        readme.write_text(updated, encoding="utf-8")
    return True
