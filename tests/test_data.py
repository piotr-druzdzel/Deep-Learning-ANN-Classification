from __future__ import annotations

from pathlib import Path

import pandas as pd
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
    assert list(pd.read_csv(data.LEGACY_CSV, nrows=0).columns[:-1]) == list(data.FEATURES)


def test_malignant_tumours_have_the_larger_nuclei(tumours: data.Tumours) -> None:
    radius = tumours.features["mean radius"]

    assert radius[tumours.malignant].mean() > radius[~tumours.malignant].mean() + 4


def test_the_label_column_of_the_2020_csv_is_named_the_wrong_way_round(
    tumours: data.Tumours,
) -> None:
    check = data.check_legacy_labels(tumours, pd.read_csv(data.LEGACY_CSV))

    assert check["rows_with_the_same_features"] == 569  # it is the same data, row for row
    assert check["coded_as"] == {"malignant": {"0": 212, "1": 0}, "benign": {"0": 0, "1": 357}}
    assert check["column_name_is_right"] is False


def test_a_csv_that_codes_malignant_as_one_passes_the_check(tumours: data.Tumours) -> None:
    honest = tumours.features.copy()
    honest[data.LEGACY_LABEL] = tumours.y

    assert data.check_legacy_labels(tumours, honest)["column_name_is_right"] is True


def test_a_csv_of_another_length_is_refused(tumours: data.Tumours) -> None:
    with pytest.raises(ValueError, match="rows"):
        data.check_legacy_labels(tumours, pd.read_csv(data.LEGACY_CSV).head(10))


def test_an_unknown_diagnosis_letter_is_refused(tmp_path: Path) -> None:
    lines = data.DATA_FILE.read_text().splitlines()[:3]
    lines[1] = lines[1].replace(",M,", ",X,", 1)
    (tmp_path / "wdbc.data").write_text("\n".join(lines))

    with pytest.raises(ValueError, match="M or B"):
        data.load(tmp_path / "wdbc.data")
