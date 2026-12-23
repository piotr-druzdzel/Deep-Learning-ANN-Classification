"""The contenders, from "always benign" to the neural network.

Nothing is tuned. The scikit-learn models run with their default settings (the logistic
regression only gets more iterations, so that it converges), and the network is the 2020 recipe.
"""

from __future__ import annotations

from dataclasses import replace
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
from cancer_ann.network import RECIPE_2020, NetworkClassifier

# The three features of the separating plane that the authors of the data published in 1995.
PLANE_1995 = ("mean texture", "worst area", "worst smoothness")

TITLES = {
    "always_benign": 'Always answer "benign"',
    "one_question": "One question about one feature",
    "plane_1995": "Logistic regression on the three features of 1995",
    "logistic": "Logistic regression",
    "neighbours": "Nearest neighbours",
    "svm": "Support-vector machine",
    "forest": "Random forest",
    "boosting": "Gradient boosting",
    "network_2020": "The 2020 neural network",
    "network_best": "The 2020 network, best weights kept",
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
    steps = [StandardScaler(), LogisticRegression(max_iter=5000)]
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


def network(seed: int = 0, *, restore_best: bool = False) -> Any:
    """The 2020 network, with its own scaling and its own early-stopping rows."""
    return NetworkClassifier(replace(RECIPE_2020, restore_best=restore_best), seed=seed)


def zoo(seed: int = 0) -> dict[str, Any]:
    """Every model of the comparison, untrained and untuned."""
    return {
        "always_benign": DummyClassifier(strategy="constant", constant=0),
        "one_question": DecisionTreeClassifier(max_depth=1, random_state=seed),
        "plane_1995": logistic(*PLANE_1995),
        "logistic": logistic(),
        "neighbours": make_pipeline(StandardScaler(), KNeighborsClassifier()),
        "svm": make_pipeline(StandardScaler(), MarginSVC()),
        "forest": RandomForestClassifier(random_state=seed),
        "boosting": HistGradientBoostingClassifier(random_state=seed),
        "network_2020": network(seed),
        "network_best": network(seed, restore_best=True),
    }
