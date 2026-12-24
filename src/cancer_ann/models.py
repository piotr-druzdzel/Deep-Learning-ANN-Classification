"""The contenders, from "always benign" to the neural network.

Nothing is tuned. The scikit-learn models run with their default settings, and the network runs
with the one recipe of ``network.py``.
"""

from __future__ import annotations

from typing import Any, Self

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from cancer_ann.data import FEATURES
from cancer_ann.network import RECIPE, NetworkClassifier

# The three features of the separating plane that the authors of the data published in 1995.
PLANE_1995 = ("mean texture", "worst area", "worst smoothness")

# One training of the network gives two rows: with the weights of its last epoch, which is what
# early stopping returns unless told otherwise, and with those of its best epoch.
NETWORKS = ("network_last", "network_best")
# The mean of the best-epoch networks of all training seeds.
ENSEMBLE = "ensemble"

TITLES = {
    "always_benign": 'Always answer "benign"',
    "one_question": "One question about one feature",
    "plane_1995": "Logistic regression on the three features of 1995",
    "logistic": "Logistic regression",
    "neighbours": "Nearest neighbours",
    "svm": "Support-vector machine",
    "forest": "Random forest",
    "boosting": "Gradient boosting",
    "network_last": "Neural network, weights of the last epoch",
    "network_best": "Neural network, best weights kept",
    "ensemble": "Five neural networks, averaged",
}


class Columns(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """Keep only the named features."""

    def __init__(self, names: tuple[str, ...]) -> None:
        self.names = names

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> Self:
        self.indices_ = [FEATURES.index(name) for name in self.names]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        chosen: np.ndarray = np.asarray(X)[:, self.indices_]
        return chosen


def logistic(*names: str) -> Any:
    """Logistic regression on standardised features: on all of them, or on the named ones."""
    steps = [StandardScaler(), LogisticRegression()]
    return make_pipeline(Columns(names), *steps) if names else make_pipeline(*steps)


class MarginSVC(SVC):  # type: ignore[misc]
    """A support-vector machine that can be scored like the other models.

    It has no probabilities of its own. Its margin is squashed into 0..1, so that 0.5 is its own
    decision boundary and the ranking of the patients is its own. The number is a score, not a
    calibrated probability.
    """

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        positive = 1 / (1 + np.exp(-self.decision_function(X)))
        return np.column_stack([1 - positive, positive])


def network(seed: int = 0) -> NetworkClassifier:
    """The network, with its own scaling and its own early-stopping rows.

    One training answers for both rows of the comparison: ``predict_proba(x)`` uses the weights
    of the last epoch and ``predict_proba(x, best=True)`` those of the best one.
    """
    return NetworkClassifier(RECIPE, seed=seed)


def zoo(seed: int = 0) -> dict[str, Any]:
    """The scikit-learn models of the comparison, untrained and untuned."""
    return {
        "always_benign": DummyClassifier(strategy="constant", constant=0),
        "one_question": DecisionTreeClassifier(max_depth=1, random_state=seed),
        "plane_1995": logistic(*PLANE_1995),
        "logistic": logistic(),
        "neighbours": make_pipeline(StandardScaler(), KNeighborsClassifier()),
        "svm": make_pipeline(StandardScaler(), MarginSVC()),
        "forest": RandomForestClassifier(random_state=seed),
        "boosting": HistGradientBoostingClassifier(random_state=seed),
    }
