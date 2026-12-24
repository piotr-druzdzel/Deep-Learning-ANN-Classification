from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from cancer_ann import data, models
from cancer_ann.network import RECIPE, NetworkClassifier


def test_every_model_has_a_title_and_can_be_cloned() -> None:
    zoo = models.zoo()

    assert [*zoo, *models.NETWORKS, models.ENSEMBLE] == list(models.TITLES)
    for model in (*zoo.values(), models.network()):
        clone(model)


def test_the_plane_of_1995_sees_three_features_only(tumours: data.Tumours) -> None:
    x = tumours.x.copy()
    others = [index for index, name in enumerate(data.FEATURES) if name not in models.PLANE_1995]
    scrambled = x.copy()
    scrambled[:, others] = np.random.default_rng(0).normal(size=(len(x), len(others)))
    plane = models.zoo()["plane_1995"].fit(x, tumours.y)

    assert np.allclose(plane.predict_proba(x), plane.predict_proba(scrambled))
    assert models.Columns(models.PLANE_1995).fit(x).transform(x).shape == (569, 3)


def test_the_support_vector_machine_is_scored_by_its_own_decisions(tumours: data.Tumours) -> None:
    x, y = tumours.x, tumours.y
    ours = models.zoo()["svm"].fit(x[:400], y[:400])
    plain = make_pipeline(StandardScaler(), SVC()).fit(x[:400], y[:400])

    score = ours.predict_proba(x[400:])[:, 1]

    assert ((score >= 0.5).astype(int) == plain.predict(x[400:])).all()
    assert ((score > 0) & (score < 1)).all()
    # The order of the patients is the order of their margins.
    assert (np.argsort(score) == np.argsort(plain.decision_function(x[400:]))).all()


def test_nothing_is_tuned() -> None:
    zoo = models.zoo()

    assert zoo["forest"].n_estimators == 100  # the default of scikit-learn
    assert (zoo["logistic"][-1].alpha, zoo["logistic"][-1].max_iter) == (1.0, 100)
    assert zoo["svm"][-1].C == 1.0
    assert zoo["neighbours"][-1].n_neighbors == 5
    network = models.network(3)
    assert isinstance(network, NetworkClassifier)
    assert network.recipe == RECIPE and network.seed == 3
    assert network.recipe.restore_best is False  # one training serves both sets of weights


def test_always_benign_misses_every_cancer(tumours: data.Tumours) -> None:
    model = models.zoo()["always_benign"].fit(tumours.x, tumours.y)

    assert model.predict(tumours.x).sum() == 0
    assert (model.predict_proba(tumours.x)[:, 1] == 0).all()


def test_one_question_asks_about_a_single_feature(tumours: data.Tumours) -> None:
    stump = models.zoo()["one_question"].fit(tumours.x, tumours.y)

    assert stump.get_depth() == 1
    assert (stump.predict(tumours.x) == tumours.y).mean() > 0.88
