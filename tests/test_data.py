from __future__ import annotations

from pathlib import Path

import pytest

from cancer_ann import data


def test_the_original_file_has_569_tumours_and_212_of_them_malignant(tumours: data.Tumours) -> None:
    assert len(tumours) == 569
    assert tumours.features.shape == (569, 30)
    assert int(tumours.malignant.sum()) == 212
    assert tumours.y.sum() == 212  # 1 is malignant, the class that must not be missed
    assert len(set(tumours.ids)) == 569


def test_the_features_are_ten_measurements_in_three_summaries() -> None:
    assert len(data.FEATURES) == 30 == len(set(data.FEATURES))
    assert data.FEATURES[0] == "mean radius"
    assert data.FEATURES[10] == "radius error"
    assert data.FEATURES[29] == "worst fractal dimension"


def test_one_means_malignant_and_malignant_tumours_have_the_larger_nuclei(
    tumours: data.Tumours,
) -> None:
    """A check of the labels against something known about the world, not against a column name."""
    radius = tumours.features["mean radius"]

    assert radius[tumours.y == 1].mean() > radius[tumours.y == 0].mean() + 4
    assert (tumours.y == 1).sum() < (tumours.y == 0).sum()  # 212 malignant, 357 benign


def test_an_unknown_diagnosis_letter_is_refused(tmp_path: Path) -> None:
    lines = data.DATA_FILE.read_text().splitlines()[:3]
    lines[1] = lines[1].replace(",M,", ",X,", 1)
    (tmp_path / "wdbc.data").write_text("\n".join(lines))

    with pytest.raises(ValueError, match="M or B"):
        data.load(tmp_path / "wdbc.data")
