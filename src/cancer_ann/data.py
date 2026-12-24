"""The Wisconsin Diagnostic Breast Cancer data, read from the original UCI file.

The original file names the diagnosis with a letter, M or B, so nothing depends on remembering
which number stood for what. Copies of this data that code the diagnosis as 0 and 1 do not agree
on which is which: scikit-learn's copy, for one, codes malignant as 0. Here 1 is malignant.

Wolberg, Mangasarian, Street and Street (1993), Breast Cancer Wisconsin (Diagnostic),
UCI Machine Learning Repository, doi:10.24432/C5DW2B, licensed CC BY 4.0.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA_FILE = Path("data/wdbc.data")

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
# the three largest values ("worst"). The names are those that scikit-learn uses.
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
