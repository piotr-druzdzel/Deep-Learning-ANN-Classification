from __future__ import annotations

import numpy as np
from sklearn.base import clone

from cancer_ann import data, models


def test_every_model_has_a_title_and_can_be_cloned() -> None:
    zoo = models.zoo()

    assert list(zoo) == list(models.TITLES)
    for model in zoo.values():
        clone(model)


def test_the_plane_of_1995_sees_three_features_only(tumours: data.Tumours) -> None:
    x = tumours.x.copy()
    others = [index for index, name in enumerate(data.FEATURES) if name not in models.PLANE_1995]
    scrambled = x.copy()
    scrambled[:, others] = np.random.default_rng(0).normal(size=(len(x), len(others)))
    plane = models.zoo()["plane_1995"].fit(x, tumours.y)

    assert np.allclose(plane.predict_proba(x), plane.predict_proba(scrambled))
    assert models.Columns(models.PLANE_1995).fit(x).transform(x).shape == (569, 3)


def test_always_benign_misses_every_cancer(tumours: data.Tumours) -> None:
    model = models.zoo()["always_benign"].fit(tumours.x, tumours.y)

    assert model.predict(tumours.x).sum() == 0
    assert (model.predict_proba(tumours.x)[:, 1] == 0).all()


def test_one_question_asks_about_a_single_feature(tumours: data.Tumours) -> None:
    stump = models.zoo()["one_question"].fit(tumours.x, tumours.y)

    assert stump.get_depth() == 1
    assert (stump.predict(tumours.x) == tumours.y).mean() > 0.88
