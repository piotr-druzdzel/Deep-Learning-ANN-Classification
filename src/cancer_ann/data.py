"""The Wisconsin Diagnostic Breast Cancer data, read from the original UCI file.

The original file names the diagnosis with a letter, M or B, so nothing depends on remembering
which number stood for what. That matters here: the course CSV that the 2020 notebook used calls
its label column ``benign_0__mal_1``, and the numbers in it mean the opposite.

Wolberg, Mangasarian, Street and Street (1993), Breast Cancer Wisconsin (Diagnostic),
UCI Machine Learning Repository, doi:10.24432/C5DW2B, licensed CC BY 4.0.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DATA_FILE = Path("data/wdbc.data")
LEGACY_CSV = Path("legacy/2020/cancer_classification.csv")
LEGACY_LABEL = "benign_0__mal_1"

# Ten measurements of the cell nuclei in each image ...
MEASUREMENTS = (
    "radius",
    "texture",
    "perimeter",
    "area",
    "smoothness",
    "compactness",
    "concavity",
    "concave points",
    "symmetry",
    "fractal dimension",
)
# ... each summarised three ways: its mean over the nuclei, its standard error, and the mean of
# the three largest values ("worst"). The names are those of the course CSV and of scikit-learn.
STATISTICS = ("mean", "error", "worst")
FEATURES = (
    *(f"mean {name}" for name in MEASUREMENTS),
    *(f"{name} error" for name in MEASUREMENTS),
    *(f"worst {name}" for name in MEASUREMENTS),
)


@dataclass(frozen=True)
class Tumours:
    """569 breast masses: 30 numbers describing the cell nuclei of each, and the diagnosis."""

    ids: np.ndarray
    features: pd.DataFrame
    malignant: np.ndarray  # True where the diagnosis is malignant

    @property
    def x(self) -> np.ndarray:
        values: np.ndarray = self.features.to_numpy(dtype=float)
        return values

    @property
    def y(self) -> np.ndarray:
        """1 for malignant, 0 for benign: the positive class is the one that must not be missed."""
        return self.malignant.astype(int)

    def __len__(self) -> int:
        return len(self.ids)


def load(path: Path = DATA_FILE) -> Tumours:
    """Read ``wdbc.data``: an ID, the letter M or B, and the 30 features, without a header."""
    table = pd.read_csv(path, header=None, names=["id", "diagnosis", *FEATURES])
    unknown = set(table["diagnosis"]) - {"M", "B"}
    if unknown:
        raise ValueError(f"{path}: diagnosis must be M or B, found {sorted(unknown)}")
    return Tumours(
        ids=table["id"].to_numpy(),
        features=table[list(FEATURES)],
        malignant=(table["diagnosis"] == "M").to_numpy(),
    )


def check_legacy_labels(tumours: Tumours, legacy: pd.DataFrame) -> dict[str, Any]:
    """Compare the CSV of the 2020 notebook with the original file, row by row.

    Returns how many rows carry the same 30 numbers, and which value of the label column the
    malignant and the benign tumours of the original file have in the CSV.
    """
    if len(legacy) != len(tumours):
        raise ValueError(f"the CSV has {len(legacy)} rows, the original file {len(tumours)}")
    same = np.isclose(legacy[list(FEATURES)].to_numpy(dtype=float), tumours.x).all(axis=1)
    label = legacy[LEGACY_LABEL].to_numpy()
    coded = {
        name: {str(value): int(((label == value) & mask).sum()) for value in (0, 1)}
        for name, mask in (("malignant", tumours.malignant), ("benign", ~tumours.malignant))
    }
    return {
        "rows": len(tumours),
        "rows_with_the_same_features": int(same.sum()),
        "label_column": LEGACY_LABEL,
        "coded_as": coded,
        "column_name_is_right": coded["malignant"]["1"] == int(tumours.malignant.sum()),
    }
