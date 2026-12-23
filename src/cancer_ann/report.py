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
    "worst": 'The ten "worst" features (largest nuclei)',
    "plane_1995": "The three features of the 1995 plane",
    "mean": "The ten means",
    "size": "Size only: radius, perimeter, area (mean and worst)",
    "error": "The ten standard errors",
}


def _row(title: str, block: dict[str, Any], *, extra: str | None = None) -> str:
    cells = [
        title,
        *([extra] if extra is not None else []),
        f"{block['accuracy']['mean'] * 100:.1f}%",
        f"{block['missed']['mean']:.1f}",
        f"{block['false_alarms']['mean']:.1f}",
        f"{block['auc']['mean']:.3f}",
    ]
    return "| " + " | ".join(cells) + " |"


def models_table(results: Path) -> str:
    """Every model of the comparison, best first."""
    summary = read_result(results, "compare")["models"]
    names = sorted(TITLES, key=lambda name: -summary[name]["accuracy"]["mean"])
    lines = [
        "| Model | Accuracy | Cancers missed, of 212 | False alarms, of 357 | AUC |",
        "|:---|---:|---:|---:|---:|",
    ]
    for name in names:
        title = f"**{TITLES[name]}**" if name.startswith("network") else TITLES[name]
        lines.append(_row(title, summary[name]))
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
        "Ten models, each trained and tested 100 times on the same folds "
        "(ten-fold cross-validation, repeated ten times). Means over the ten repeats.\n\n"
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
